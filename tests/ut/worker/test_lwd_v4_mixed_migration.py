# SPDX-License-Identifier: Apache-2.0
"""CPU checks for V4 transport and mixed batches, without importing the NPU plugin.

Run this file directly with a Python environment containing torch and numpy.
These checks do not validate HCCL streams or NPU graph execution.

The fake endpoint owns per-request host buffers and derives every window from
native scheduling watermarks. Non-endpoint ranks receive exactly one complete
TP broadcast. Full-prompt M-RoPE bytes arrive with ``NewRequestData`` and are
primed before the base preparation observes request state.
"""

import ast
import importlib.util
import sys
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"
SPEC = importlib.util.spec_from_file_location("routing", ROOT / "worker/lwd_hash/lwd_hash_routing.py")
routing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(routing)

# The payload layout imports by package path; register the already-loaded
# routing module under it so the plugin __init__ stays out of this file.
sys.modules.setdefault("vllm_ascend.worker.lwd_hash.lwd_hash_routing", routing)
_LAYOUT_SPEC = importlib.util.spec_from_file_location("lwd_up_payload", ROOT / "worker/lwd_hash/lwd_up_payload.py")
up_payload = importlib.util.module_from_spec(_LAYOUT_SPEC)
sys.modules["lwd_up_payload"] = up_payload
_LAYOUT_SPEC.loader.exec_module(up_payload)


def load_methods(path, names, base=object, extra_classes=(), **globals_):
    """Compile real methods with a stub base to isolate hardware dependencies."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    cls = next(node for node in classes if any(isinstance(m, ast.FunctionDef) and m.name in names for m in node.body))
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    constants = [n for n in tree.body if isinstance(n, ast.Assign)]
    helpers = [n for n in classes if n.name in extra_classes]
    namespace = dict(Base=base, torch=torch, np=np, NamedTuple=NamedTuple, **globals_)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future] + constants + helpers + [cls], type_ignores=[]))
    exec(compile(module, str(ROOT / path), "exec"), namespace)
    return namespace[cls.name]


RUNNER = "worker/lwd_cloud_model/lwd_cloud_model_runner.py"


class TestHashLayerConfig(unittest.TestCase):
    def test_new_config_without_legacy_attribute(self) -> None:
        config = NS(
            model_type="deepseek_v4", num_hidden_layers=4, mlp_layer_types=["hash_moe", "hash_moe", "moe", "moe"]
        )
        self.assertEqual(routing.hash_layer_count(config), 2)

    def test_new_layout_takes_precedence(self) -> None:
        config = NS(model_type="deepseek_v4", num_hidden_layers=2, mlp_layer_types=["moe", "moe"], num_hash_layers=2)
        self.assertEqual(routing.hash_layer_count(config), 0)

    def test_legacy_and_non_v4(self) -> None:
        config = NS(model_type="deepseek_v4", num_hidden_layers=4, num_hash_layers=2)
        self.assertEqual(routing.hash_layer_count(config), 2)
        self.assertEqual(routing.hash_layer_count(NS(model_type="qwen3_5")), 0)

    def test_non_prefix_layout_is_rejected(self) -> None:
        for kinds in (["moe", "hash_moe"], ["hash_moe", "moe", "hash_moe"]):
            with self.subTest(kinds=kinds), self.assertRaisesRegex(ValueError, "contiguous prefix"):
                routing.hash_layer_count(NS(model_type="deepseek_v4", num_hidden_layers=3, mlp_layer_types=kinds))

    def test_missing_or_invalid_counts_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires"):
            routing.hash_layer_count(NS(model_type="deepseek_v4", num_hidden_layers=4))
        for count in (-1, 5, True, "2"):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "Invalid"):
                routing.hash_layer_count(NS(model_type="deepseek_v4", num_hidden_layers=4, num_hash_layers=count))


class TestHashTransport(unittest.TestCase):
    def test_lossless_ids_above_bf16_integer_precision(self):
        layout = up_payload.LwdUpPayloadLayout(hidden_size=4, num_hash_layers=1, hash_top_k=2)
        embeds = torch.arange(12).reshape(3, 4).to(torch.bfloat16)
        ids = torch.tensor([0, 257, 511, 1023, 4095, 65535]).reshape(3, 1, 2)
        payload = layout.pack(embeds, expert_ids=ids)
        actual_embeds, actual_ids, engram = layout.unpack(payload, 3)
        self.assertTrue(torch.equal(actual_embeds, embeds))
        self.assertTrue(torch.equal(actual_ids, ids))
        self.assertIsNone(engram)
        with self.assertRaises(ValueError):
            layout.unpack(payload[:-1], 3)

    def test_engram_segment_rides_beside_the_expert_ids(self):
        """Both tails present: each is carved by its own per-row size."""
        layout = up_payload.LwdUpPayloadLayout(
            hidden_size=4, num_hash_layers=1, hash_top_k=2, num_engram_layers=2, num_engram_cols=3
        )
        embeds = torch.arange(8).reshape(2, 4).to(torch.bfloat16)
        ids = torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.int32)
        hashes = torch.arange(12).reshape(2, 2, 3).to(torch.int32)
        payload = layout.pack(embeds, expert_ids=ids, engram_hashes=hashes)
        self.assertEqual(payload.numel(), layout.numel(2))
        actual_embeds, actual_ids, actual_hashes = layout.unpack(payload, 2)
        self.assertTrue(torch.equal(actual_embeds, embeds))
        self.assertTrue(torch.equal(actual_ids, ids))
        self.assertTrue(torch.equal(actual_hashes, hashes))

    def test_a_segment_the_layout_does_not_have_is_rejected(self):
        """Mismatched layouts must fail here, not address wrong rows later."""
        layout = up_payload.LwdUpPayloadLayout(hidden_size=4)
        embeds = torch.arange(8).reshape(2, 4).to(torch.bfloat16)
        with self.assertRaises(ValueError):
            layout.pack(embeds, expert_ids=torch.ones(2, 1, 2, dtype=torch.int32))
        with self.assertRaises(ValueError):
            up_payload.LwdUpPayloadLayout(hidden_size=4, num_hash_layers=1)

    def test_reordered_mixed_requests_and_chunk_offsets(self):
        state = routing.LwdHashRoutingState(1, 2, 1024)
        a = torch.tensor([[[257, 511]], [[7, 8]]])
        b = torch.tensor([[[9, 10]], [[11, 12]]])
        state.add_chunk("a", 4, 2, a)
        state.add_chunk("b", 2, 0, b)
        batch, mask = state.build_batch(["decode", "b", "a"], [2, 2, 2], [9, 0, 2], [4, 2, 4])
        self.assertEqual(mask.tolist(), [False, False, True, True, True, True])
        self.assertTrue(torch.equal(batch[2:4], b))
        self.assertTrue(torch.equal(batch[4:6], a))
        table = torch.arange(32).reshape(16, 2).int()
        # Prompt placeholders must never be used as vocabulary indices.
        actual = routing.merge_hash_expert_ids(table, torch.tensor([2, 3, 99999, -77, -1, 99999]), batch[:, 0], mask)
        self.assertTrue(torch.equal(actual[:2], table[[2, 3]]))
        self.assertTrue(torch.equal(actual[2:], batch[2:, 0]))
        state.discard("a")
        with self.assertRaisesRegex(ValueError, "Missing LWD"):
            state.build_batch(["a"], [2], [2], [4])

    def test_invalid_or_missing_chunks_fail(self):
        state = routing.LwdHashRoutingState(1, 2, 8)
        ids = torch.zeros(2, 1, 2, dtype=torch.int32)
        for offset, chunk in [(3, ids), (0, ids + 8), (0, ids[:, :, :1])]:
            with self.subTest(offset=offset, shape=chunk.shape), self.assertRaises(ValueError):
                state.add_chunk("p", 4, offset, chunk)
        state.add_chunk("p", 4, 2, ids)
        with self.assertRaisesRegex(ValueError, "Missing LWD"):
            state.build_batch(["p"], [2], [0], [4])


class TestMixedEmbeddingMasks(unittest.TestCase):
    def test_device_mask_uses_corrected_positions_and_preserves_prompt(self):
        cls = load_methods(RUNNER, {"_lwd_refresh_decode_embedding_mask", "_lwd_preprocess_prompt_embeds"})
        runner = cls()
        runner.input_batch = NS(
            req_ids=["decode", "prompt"],
            num_prompt_tokens_cpu_tensor=torch.tensor([4, 3]),
        )
        runner._lwd_prompt_lens_gpu = torch.zeros(2, dtype=torch.int32)
        runner.req_indices = NS(gpu=torch.tensor([0, 0, 1, 1, 1]))
        runner.positions = torch.tensor([4, 5, 0, 1, 2, 99])
        runner.is_token_ids = NS(gpu=torch.zeros(6, dtype=torch.bool))
        runner.input_ids = NS(gpu=torch.tensor([2, 3, 99999, -77, -1, 0]))
        runner.inputs_embeds = NS(gpu=torch.full((6, 2), 42.0))
        table = torch.arange(16, dtype=torch.float32).reshape(8, 2)
        runner.model = NS(embed_input_ids=lambda input_ids: table[input_ids])
        runner.uses_mrope = False
        runner.uses_xdrope_dim = 0
        runner.lwd_hash_state = None
        runner._init_model_kwargs = dict
        output = NS(total_num_scheduled_tokens=5)
        runner._lwd_refresh_decode_embedding_mask(output)
        result = runner._lwd_preprocess_prompt_embeds(output, 6)
        self.assertEqual(runner.is_token_ids.gpu[:5].tolist(), [True, True, False, False, False])
        self.assertTrue(torch.equal(result[1][:2], table[[2, 3]]))
        self.assertTrue(torch.equal(result[1][2:5], torch.full((3, 2), 42.0)))
        self.assertEqual(result[2][-1], 0)

    def test_cpu_fallback_handles_optimistic_decode_positions(self):
        cls = load_methods(RUNNER, {"_lwd_rebuild_is_token_ids_mask"})
        runner = cls()
        runner.input_batch = NS(
            req_prompt_embeds={1: object()},
            num_computed_tokens_cpu=np.array([100, 0, 2]),
            num_prompt_tokens=np.array([4, 3, 4]),
        )
        runner.is_token_ids = NS(np=np.zeros(9, dtype=bool))
        runner._lwd_rebuild_is_token_ids_mask(np.array([2, 3, 3]))
        self.assertEqual(runner.is_token_ids.np[:8].tolist(), [True, True, False, False, False, False, False, True])


def expert_tail(ids):
    return ids.contiguous().view(torch.uint8).to(torch.bfloat16).flatten()


def host_request(embeds, ids, consumed):
    prompt_rows = embeds.shape[0]
    tail_per_row = 4 * ids.shape[1] * ids.shape[2]
    tail_off = embeds.numel()
    return NS(
        host=torch.cat([embeds.flatten(), expert_tail(ids)]),
        hidden_size=embeds.shape[1],
        prompt_rows=prompt_rows,
        recv_rows=prompt_rows,
        consumed=consumed,
        tail_off=tail_off,
        tail_range_at=lambda index, base, rows: (
            tail_off + base * tail_per_row,
            tail_off + (base + rows) * tail_per_row,
        ),
    )


class FakeHostStager:
    def __init__(self, requests):
        self.requests = requests
        self.events = []

    def consumed_rows(self, req_id):
        req = self.requests.get(req_id)
        return req.consumed if req is not None else 0

    def rewind_consumed(self, req_id, to_rows):
        req = self.requests.get(req_id)
        if req is None:
            return False
        if to_rows < 0 or to_rows > req.consumed:
            raise ValueError("invalid rewind target")
        req.consumed = to_rows
        self.events.append(("rewind", req_id, to_rows))
        return True

    def skip_consumed(self, req_id, to_rows):
        req = self.requests.get(req_id)
        if req is None:
            return False
        if to_rows < req.consumed or to_rows > req.recv_rows:
            raise ValueError("invalid skip target")
        req.consumed = to_rows
        self.events.append(("skip", req_id, to_rows))
        return True

    def take_req(self, req_id):
        return self.requests.get(req_id)

    def segment_for(self, req_id, rows):
        req = self.requests[req_id]
        if req.consumed + rows > req.recv_rows:
            raise RuntimeError("host arrival watermark exceeded")
        start = req.consumed * req.hidden_size
        return start, rows * req.hidden_size, -1

    def consume(self, req_id, rows):
        self.requests[req_id].consumed += rows


class TestCloudPreemption(unittest.TestCase):
    def setUp(self):
        self.embeds = torch.arange(8).reshape(4, 2).to(torch.bfloat16)
        self.ids = torch.zeros(4, 1, 2, dtype=torch.int32)
        self.stager = FakeHostStager(
            {
                "a": host_request(self.embeds, self.ids, consumed=2),
                "decode": host_request(self.embeds[:2], self.ids[:2], consumed=2),
            }
        )

        class Base:
            def _update_states(inner, scheduler_output):
                self.stager.events.append(("base", self.stager.consumed_rows("a")))
                return "base"

        self.logger = Mock()
        cls = load_methods(
            RUNNER,
            {"_update_states", "_lwd_rewind_preempted_requests"},
            base=Base,
            lwd_logger=self.logger,
        )
        self.runner = cls()
        self.runner.worker = NS(_lwd_is_early_recv_endpoint=True, _lwd_stager=self.stager)
        self.runner.lwd_engram_inputs = None

    def output(self, *req_computed, new_reqs=()):
        return NS(
            scheduled_new_reqs=list(new_reqs),
            scheduled_cached_reqs=NS(
                req_ids=[req_id for req_id, _ in req_computed],
                num_computed_tokens=[computed for _, computed in req_computed],
            ),
        )

    def test_rewind_precedes_base_update(self):
        self.assertEqual(self.runner._update_states(self.output(("a", 1))), "base")
        self.assertEqual(self.stager.events, [("rewind", "a", 1), ("base", 1)])
        self.logger.info.assert_called_once_with(
            "[LWD][cloud-runner] REWIND req=%s: host read pointer %d -> %d (preemption recompute; payload retained)",
            "a",
            2,
            1,
        )

    def test_initial_bounded_replay_rewinds_before_base_update(self):
        output = self.output(new_reqs=[NS(req_id="a", prompt_embeds=None, num_computed_tokens=1)])

        self.assertEqual(self.runner._update_states(output), "base")
        self.assertEqual(self.stager.events, [("rewind", "a", 1), ("base", 1)])

    def test_initial_hit_without_replay_keeps_host_pointer(self):
        output = self.output(new_reqs=[NS(req_id="a", prompt_embeds=None, num_computed_tokens=2)])

        self.assertEqual(self.runner._update_states(output), "base")
        self.assertEqual(self.stager.events, [("base", 2)])

    def test_self_hit_skips_forward_and_decode_does_not_skip(self):
        self.runner._update_states(self.output(("a", 3), ("decode", 9)))
        self.assertEqual(self.stager.events, [("skip", "a", 3), ("base", 3)])
        self.assertEqual(self.stager.consumed_rows("decode"), 2)
        self.logger.info.assert_called_once_with(
            "[LWD][cloud-runner] SKIP req=%s: host read pointer %d -> %d (re-admission hit)",
            "a",
            2,
            3,
        )

        for worker in (
            NS(_lwd_is_early_recv_endpoint=False, _lwd_stager=self.stager),
            NS(_lwd_is_early_recv_endpoint=True, _lwd_stager=None),
        ):
            self.runner.worker = worker
            self.runner._update_states(self.output(("a", 0)))
            self.assertEqual(self.stager.consumed_rows("a"), 3)


class FakeCopyTensor:
    def __init__(self, value, *, always_mismatch=False):
        self.value = value
        self.always_mismatch = always_mismatch
        self.copies = 0
        self.non_blocking = []

    def copy_(self, src, non_blocking):
        self.non_blocking.append(non_blocking)
        self.copies += 1
        if self.always_mismatch:
            return self
        self.value.copy_(src.value)
        return self

    def __getitem__(self, item):
        return self.value[item]

    def __getattr__(self, name):
        return getattr(self.value, name)


class TestH2DVerifyAfterReady(unittest.TestCase):
    def setUp(self):
        self.logger = Mock()
        cls = load_methods(
            RUNNER,
            {"_lwd_h2d_verify_after_ready"},
            lwd_logger=self.logger,
        )
        self.runner = cls()
        self.stream = Mock()

    def verify(self, src, dst, *, strict=True):
        npu = NS(current_stream=lambda: self.stream)
        with patch.object(torch, "npu", npu, create=True):
            self.runner._lwd_h2d_verify_after_ready(dst, src, "req", strict=strict)

    def test_lost_async_copy_is_retried(self):
        src = FakeCopyTensor(torch.tensor([1.0, 2.0, 3.0]))
        dst = FakeCopyTensor(torch.zeros(3))

        self.verify(src, dst)

        self.assertTrue(torch.equal(dst.value, src.value))
        self.assertEqual(dst.non_blocking, [False])
        self.stream.synchronize.assert_called_once()
        self.logger.warning.assert_called_once()

    def test_head16_zero_but_full_window_loss_is_retried(self):
        src = FakeCopyTensor(torch.cat([torch.zeros(16), torch.tensor([1.0])]))
        dst = FakeCopyTensor(torch.zeros(17))

        self.verify(src, dst)

        self.assertTrue(torch.equal(dst.value, src.value))
        self.assertEqual(dst.non_blocking, [False])
        self.logger.warning.assert_called_once()

    def test_completed_async_copy_passes_without_retry(self):
        samples = (
            torch.zeros(4),
            torch.tensor([1.0, -1.0, 2.0, -2.0]),
            torch.tensor([torch.nan, 1.0, -1.0, 0.0]),
        )
        for sample in samples:
            with self.subTest(sample=sample):
                self.stream.reset_mock()
                src = FakeCopyTensor(sample)
                dst = FakeCopyTensor(sample.clone())

                self.verify(src, dst)

                self.assertEqual(dst.copies, 0)
                self.stream.synchronize.assert_not_called()

    def test_retry_failure_honors_strict_mode(self):
        src = FakeCopyTensor(torch.tensor([1.0, 2.0, 3.0]))
        for strict in (True, False):
            with self.subTest(strict=strict):
                self.stream.reset_mock()
                self.logger.reset_mock()
                dst = FakeCopyTensor(torch.zeros(3), always_mismatch=True)
                if strict:
                    with self.assertRaisesRegex(RuntimeError, "H2D copy mismatch twice"):
                        self.verify(src, dst, strict=True)
                else:
                    self.verify(src, dst, strict=False)
                self.assertEqual(dst.non_blocking, [False])
                self.stream.synchronize.assert_called_once()
                self.logger.warning.assert_called_once()

    def test_mismatching_nan_honors_strict_mode(self):
        src = FakeCopyTensor(torch.tensor([torch.nan, 1.0]))
        for strict in (True, False):
            with self.subTest(strict=strict):
                self.stream.reset_mock()
                dst = FakeCopyTensor(torch.zeros(2), always_mismatch=True)
                if strict:
                    with self.assertRaisesRegex(RuntimeError, "H2D copy mismatch twice"):
                        self.verify(src, dst, strict=True)
                else:
                    self.verify(src, dst, strict=False)
                self.assertEqual(dst.non_blocking, [False])
                self.stream.synchronize.assert_called_once()


class TestH2DStagedVerification(unittest.TestCase):
    def setUp(self):
        self.logger = Mock()
        cls = load_methods(
            RUNNER,
            {"_lwd_stage_window", "_lwd_h2d_stream"},
            time=time,
            lwd_logger=self.logger,
        )
        self.runner = cls()
        self.runner._lwd_win_used_ev = [None]
        self.runner._lwd_stage_one_request = Mock()
        self.runner._lwd_verify_staged_plan = Mock()
        self.stager = NS(consume=Mock())
        self.plan = [NS(req_id="a", rows=1)]
        self.dev = torch.zeros(2)

    def stage(self):
        layout = NS(
            hidden_size=2,
            segment_offsets=lambda total_rows: (0, 0),
            tail_sizes_per_token=(),
        )
        stream = NS(wait_event=Mock())
        compute_stream = NS(wait_event=Mock(), synchronize=Mock())
        npu = NS(
            Stream=lambda: stream,
            stream=lambda stream: nullcontext(),
            Event=lambda: NS(record=Mock()),
            current_stream=lambda: compute_stream,
        )
        with patch.object(torch, "npu", npu, create=True):
            self.runner._lwd_stage_window(self.stager, self.plan, self.dev, 0, layout)

    def test_only_first_window_is_verified(self):
        for _ in range(2):
            self.stage()

        self.assertEqual(self.runner._lwd_verify_staged_plan.call_count, 1)
        self.assertEqual(self.runner._lwd_stage_one_request.call_count, 2)

    def test_new_stream_restarts_verification(self):
        self.stage()
        self.runner._lwd_h2d_copy_stream = None

        self.stage()

        self.assertEqual(self.runner._lwd_verify_staged_plan.call_count, 2)
        self.assertTrue(self.runner._lwd_h2d_verified)


class TestMixedInjection(unittest.TestCase):
    def setUp(self):
        class Base:
            def _update_states(self, scheduler_output):
                self.base_update_consumed = self.worker._lwd_stager.consumed_rows("a")

            def _prepare_inputs(self, scheduler_output, counts):
                self.positions_seen_by_base = {
                    rid: state.mrope_positions.clone() for rid, state in self.requests.items()
                }
                self.inputs_embeds.gpu.fill_(-42)
                return "prepared"

        cls = load_methods(
            RUNNER,
            {
                "_update_states",
                "_lwd_rewind_preempted_requests",
                "_prepare_inputs",
                "_lwd_harvest_up_batches",
                "_lwd_apply_up_mrope_positions",
                "_lwd_prompt_plan",
                "_lwd_stage_window",
                "_lwd_h2d_stream",
                "_lwd_window_device",
                "_lwd_stage_one_request",
                "_lwd_verify_staged_plan",
                "_lwd_h2d_verify_after_ready",
                "_lwd_inject_remote_embeds",
                "_lwd_decode_expert_ids",
                "_lwd_prime_mrope_positions",
                "_lwd_prepare_hash_batch",
                "lwd_up_layout",
            },
            base=Base,
            extra_classes=("LwdPromptWindow", "LwdUpWindow"),
            time=time,
            lwd_logger=NS(info=lambda *args: None),
            hash_layer_count=routing.hash_layer_count,
            SchedulerOutput=object,
            SpecDecodeMetadata=object,
            LwdHostStager=object,
            LwdUpPayloadLayout=up_payload.LwdUpPayloadLayout,
            parse_edge_id=lambda req_id: ("edge", req_id),
            lwd_evs_positions_enabled=lambda _config: False,
            LWD_EVS_POSITION_DIMS=3,
            get_tp_group=lambda: self.runner._fake_tp_group,
            dist=NS(
                get_rank=lambda: 1 if self.runner.worker._lwd_is_early_recv_endpoint else 0,
                broadcast=lambda *args, **kwargs: torch.distributed.broadcast(*args, **kwargs),
            ),
        )
        self.runner = cls()

        class FakeConnection(NamedTuple):
            edge_id: str

        self.connection = FakeConnection("edge")
        self.runner._fake_tp_group = NS(world_size=1)
        self.a_embeds = torch.arange(8).reshape(4, 2).to(torch.bfloat16)
        self.b_embeds = (torch.arange(4) + 20).reshape(2, 2).to(torch.bfloat16)
        self.a_ids = torch.tensor(
            [[[257, 511]], [[2, 3]], [[4, 5]], [[1023, 4095]]],
            dtype=torch.int32,
        )
        self.b_ids = torch.tensor([[[65535, 7]], [[8, 9]]], dtype=torch.int32)
        self.stager = FakeHostStager(
            {
                "a": host_request(self.a_embeds, self.a_ids, consumed=2),
                "b": host_request(self.b_embeds, self.b_ids, consumed=0),
            }
        )
        self.expected_payload = torch.cat(
            [
                self.a_embeds[2:].flatten(),
                self.b_embeds.flatten(),
                expert_tail(self.a_ids[2:]),
                expert_tail(self.b_ids),
            ]
        )
        self.runner.worker = NS(
            _lwd_is_early_recv_endpoint=True,
            _lwd_stager=self.stager,
            _lwd_connections=(self.connection,),
            _lwd_up_src_ranks={self.connection: 1},
        )
        self.runner.device = torch.device("cpu")
        self.runner.vllm_config = NS(scheduler_config=NS(max_num_batched_tokens=8))
        # `get_hf_text_config` asks the config for its text sub-config; a pure
        # text model answers with itself.
        hf_config = NS(
            model_type="deepseek_v4",
            num_hidden_layers=2,
            num_hash_layers=1,
            num_experts_per_tok=2,
        )
        hf_config.get_text_config = lambda: hf_config
        self.runner.model_config = NS(get_hidden_size=lambda: 2, hf_config=hf_config)
        # Class attribute on the real runner; load_methods keeps only methods.
        self.runner._lwd_up_layout_cached = None
        self.runner.input_batch = NS(
            num_reqs=3,
            req_ids=["a", "decode", "b"],
            num_prompt_tokens=[4, 4, 2],
            num_computed_tokens_cpu=[2, 9, 0],
            req_prompt_embeds={0: torch.zeros(4, 2), 2: torch.zeros(2, 2)},
            is_token_ids=np.ones((3, 16), dtype=bool),
        )
        self.runner.inputs_embeds = NS(gpu=torch.full((6, 2), -42.0))
        self.runner.lwd_hash_state = routing.LwdHashRoutingState(1, 2, 65536)
        # The real runner's __init__ leaves Engram inputs unset until load_model.
        self.runner.lwd_engram_inputs = None
        self.runner._lwd_hash_experts = torch.zeros(6, 1, 2, dtype=torch.int32)
        self.runner._lwd_hash_prompt_mask = torch.zeros(6, dtype=torch.bool)
        self.runner.requests = {
            "a": NS(mrope_positions=torch.zeros(3, 4, dtype=torch.int64)),
            "b": NS(mrope_positions=torch.zeros(3, 2, dtype=torch.int64)),
        }
        self.runner._lwd_rebuild_is_token_ids_mask = lambda counts: None
        self.runner._lwd_release_consumed_prompt_embeds = lambda: None

    def inject(self, tp_group=None, new_reqs=(), counts=(2, 2, 2)):
        events = []

        class Event:
            def record(self, stream=None):
                self.stream = stream
                events.append(("record", self))

        self.h2d_stream = NS(wait_event=lambda event: events.append(("h2d_wait", event)))
        self.compute_stream = NS(
            record_event=Mock(return_value=Event()),
            wait_event=lambda event: events.append(("compute_wait", event)),
            synchronize=lambda: None,
        )
        npu = NS(
            Stream=lambda: self.h2d_stream,
            stream=lambda stream: nullcontext(),
            Event=Event,
            current_stream=lambda device=None: self.compute_stream,
        )
        parallel = NS(get_tp_group=lambda: tp_group or NS(world_size=1))
        self.runner._fake_tp_group = tp_group or NS(world_size=1)
        output = NS(scheduled_new_reqs=list(new_reqs))
        with (
            patch.dict(sys.modules, {"vllm.distributed.parallel_state": parallel}),
            patch.object(torch, "npu", npu, create=True),
            patch.object(torch.Tensor, "record_stream", return_value=None),
        ):
            self.assertEqual(self.runner._prepare_inputs(output, counts), "prepared")
        self.npu_events = events

    def test_arrival_windows_follow_native_request_order(self):
        self.inject()
        actual = self.runner.inputs_embeds.gpu
        self.assertTrue(torch.equal(actual[:2], self.a_embeds[2:]))
        self.assertTrue(torch.equal(actual[2:4], torch.full((2, 2), -42.0)))
        self.assertTrue(torch.equal(actual[4:], self.b_embeds))
        window = self.runner._lwd_win_dev[0][: self.expected_payload.numel()]
        self.assertTrue(torch.equal(window, self.expected_payload))
        batch, mask = self.runner.lwd_hash_state.build_batch(["a", "decode", "b"], [2, 2, 2], [2, 9, 0], [4, 4, 2])
        self.assertTrue(torch.equal(batch[:2], self.a_ids[2:]))
        self.assertTrue(torch.equal(batch[4:], self.b_ids))
        self.assertEqual(mask.tolist(), [True, True, False, False, True, True])
        self.assertEqual(self.stager.consumed_rows("a"), 4)
        self.assertEqual(self.stager.consumed_rows("b"), 2)

    def test_h2d_copies_are_submitted_without_blocking(self):
        original_copy = torch.Tensor.copy_
        copies = []

        def recording_copy(tensor, src, non_blocking=False):
            if tensor.ndim == 1 and src.ndim == 1 and tensor.dtype == torch.bfloat16 and src.dtype == torch.bfloat16:
                copies.append(non_blocking)
            return original_copy(tensor, src, non_blocking=non_blocking)

        with patch.object(torch.Tensor, "copy_", new=recording_copy):
            self.inject()

        self.assertEqual(len(copies), 4)
        self.assertTrue(all(copies))

    def test_preemption_rereads_embeddings_and_dsv4_tail(self):
        self.runner.input_batch.num_computed_tokens_cpu = [0, 9, 0]
        self.runner.inputs_embeds = NS(gpu=torch.full((8, 2), -42.0))
        self.runner._lwd_hash_experts = torch.zeros(8, 1, 2, dtype=torch.int32)
        self.runner._lwd_hash_prompt_mask = torch.zeros(8, dtype=torch.bool)
        output = NS(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=NS(req_ids=["a"], num_computed_tokens=[0]),
        )
        self.runner._update_states(output)
        self.assertEqual(self.runner.base_update_consumed, 0)

        self.inject(counts=[4, 2, 2])
        expected_payload = torch.cat(
            [
                self.a_embeds.flatten(),
                self.b_embeds.flatten(),
                expert_tail(self.a_ids),
                expert_tail(self.b_ids),
            ]
        )
        actual = self.runner.inputs_embeds.gpu
        self.assertTrue(torch.equal(actual[:4], self.a_embeds))
        self.assertTrue(torch.equal(actual[4:6], torch.full((2, 2), -42.0)))
        self.assertTrue(torch.equal(actual[6:], self.b_embeds))
        window = self.runner._lwd_win_dev[0][: expected_payload.numel()]
        self.assertTrue(torch.equal(window, expected_payload))
        batch, mask = self.runner.lwd_hash_state.build_batch(["a", "decode", "b"], [4, 2, 2], [0, 9, 0], [4, 4, 2])
        expected_batch = torch.cat([self.a_ids, torch.zeros_like(self.b_ids), self.b_ids])
        self.assertTrue(torch.equal(batch, expected_batch))
        self.assertEqual(mask.tolist(), [True] * 4 + [False] * 2 + [True] * 2)

    def test_h2d_ready_precedes_compute_and_used_follows_injection(self):
        self.inject()
        self.compute_stream.record_event.assert_called_once_with()
        self.assertEqual([event[0] for event in self.npu_events], ["h2d_wait", "record", "compute_wait", "record"])
        self.assertIs(self.npu_events[0][1], self.compute_stream.record_event.return_value)
        ready = self.npu_events[1][1]
        self.assertIs(ready.stream, self.h2d_stream)
        self.assertIs(self.npu_events[2][1], ready)
        self.assertIs(self.runner._lwd_win_used_ev[0], self.npu_events[3][1])

    def test_device_windows_rotate_and_fence_new_storage(self):
        stream = Mock()
        initial, extra, resized = Mock(), Mock(), Mock()
        stream.record_event.side_effect = [initial, extra, resized]
        current_stream = Mock(return_value=stream)
        with patch.object(torch, "npu", NS(current_stream=current_stream), create=True):
            size = self.expected_payload.numel()
            first, first_idx = self.runner._lwd_window_device(size)
            _, second_idx = self.runner._lwd_window_device(size)
            third, third_idx = self.runner._lwd_window_device(size)
            self.assertEqual(self.runner._lwd_win_used_ev, [initial, initial])
            self.runner._lwd_window_device(size, min_depth=3)
            self.assertEqual(self.runner._lwd_win_used_ev, [initial, initial, extra])
            self.runner._lwd_window_device(self.runner._lwd_win_dev[0].numel() + 1)
            self.assertEqual(self.runner._lwd_win_used_ev, [resized, resized])
        self.assertEqual(stream.record_event.call_count, 3)
        self.assertEqual((first_idx, second_idx, third_idx), (0, 1, 0))
        self.assertEqual(first.data_ptr(), third.data_ptr())

    def test_consumed_must_equal_native_watermark(self):
        self.stager.requests["a"].consumed = 1
        with self.assertRaisesRegex(RuntimeError, "STAGE POSITION MISMATCH"):
            self.inject()

    def test_full_mrope_is_visible_before_base_preparation(self):
        positions = torch.tensor(
            [[1, 3, 6, 9], [2, 4, 7, 8], [0, 2, 5, 6]],
            dtype=torch.int64,
        )
        new_req = NS(req_id="a", prompt_len=4, lwd_mrope_positions=positions.numpy().tobytes())
        self.inject(new_reqs=[new_req])
        self.assertTrue(torch.equal(self.runner.positions_seen_by_base["a"], positions))
        self.assertEqual(self.runner.requests["a"].mrope_position_delta, 6)
        self.assertFalse(self.runner.positions_seen_by_base["b"].any())

    def test_full_mrope_rejects_wrong_payload_length(self):
        new_req = NS(req_id="a", prompt_len=4, lwd_mrope_positions=b"too-short")
        with self.assertRaisesRegex(RuntimeError, "payload bytes"):
            self.inject(new_reqs=[new_req])

    def test_hash_staging_runs_after_injection(self):
        self.inject()
        self.assertTrue(torch.equal(self.runner._lwd_hash_experts[:2], self.a_ids[2:]))
        self.assertTrue(torch.equal(self.runner._lwd_hash_experts[4:], self.b_ids))
        self.assertEqual(self.runner._lwd_hash_prompt_mask.tolist(), [True, True, False, False, True, True])

    def test_tp_receiver_broadcasts_complete_payload_once(self):
        self.runner.worker._lwd_is_early_recv_endpoint = False
        native_empty = torch.empty
        sizes = []
        broadcasts = []

        def allocate(size, **kwargs):
            sizes.append(size)
            return native_empty(size, dtype=kwargs["dtype"], device=kwargs.get("device"))

        def broadcast(tensor, **kwargs):
            self.assertEqual(kwargs["src"], 1)
            tensor.copy_(self.expected_payload)
            broadcasts.append(("launch", tensor.numel()))
            return NS(wait=lambda: broadcasts.append(("wait", tensor.numel())))

        positions = torch.arange(12, dtype=torch.int64).view(3, 4)
        new_req = NS(req_id="a", prompt_len=4, lwd_mrope_positions=positions.numpy().tobytes())
        with (
            patch.object(torch, "empty", side_effect=allocate),
            patch("torch.distributed.broadcast", side_effect=broadcast),
        ):
            self.inject(NS(world_size=2, ranks=[1, 2], device_group=object()), [new_req])
        self.assertEqual(sizes, [self.expected_payload.numel()])
        self.assertEqual(
            broadcasts,
            [("launch", self.expected_payload.numel()), ("wait", self.expected_payload.numel())],
        )
        self.assertTrue(torch.equal(self.runner._lwd_hash_experts[:2], self.a_ids[2:]))
        self.assertTrue(torch.equal(self.runner.positions_seen_by_base["a"], positions))


class TestExternalEmbeddingSP(unittest.TestCase):
    def test_main_and_mtp_shard_only_embedding_rows(self):
        class Base:
            def _model_forward(self, *args, **kwargs):
                return args

            def _run_merged_draft(self, *args):
                return args

        context = NS(flash_comm_v1_enabled=True, pad_size=1)
        group = NS(world_size=2, rank_in_group=1)
        globals_ = dict(get_forward_context=lambda: context, get_tp_group=lambda: group)
        main = load_methods(RUNNER, {"_model_forward"}, Base, **globals_)()
        main.supports_mm_inputs = False
        main.lwd_hash_state = None
        mtp = load_methods("worker/lwd_cloud_model/lwd_mtp_proposer.py", {"_run_merged_draft"}, Base, **globals_)()
        mtp.is_multimodal_model = False
        embeds = torch.arange(6).reshape(3, 2).float()
        positions = torch.arange(3)
        main_result = main._model_forward(3, positions=positions, inputs_embeds=embeds)
        mtp_result = mtp._run_merged_draft(3, 1, None, positions, embeds, None, 3)
        expected = torch.tensor([[4.0, 5.0], [0.0, 0.0]])
        self.assertTrue(torch.equal(main_result[4], expected))
        self.assertTrue(torch.equal(mtp_result[4], expected))
        self.assertIs(main_result[2], positions)
        self.assertIs(mtp_result[3], positions)
        with self.assertRaisesRegex(ValueError, "full-token"):
            main._model_forward(3, inputs_embeds=embeds[:2])
        with self.assertRaisesRegex(ValueError, "full-token"):
            mtp._run_merged_draft(3, 1, None, positions, embeds[:2], None, 3)


if __name__ == "__main__":
    unittest.main()
