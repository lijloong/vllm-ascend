# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Regression tests for deterministic LWD cloud ranking and edge replay."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="LWD rank replay needs torch")

from vllm_ascend.worker.lwd_cloud_model.lwd_cloud_model_runner import (  # noqa: E402
    LwdCloudModelRunner,
)
from vllm_ascend.worker.lwd_cloud_model.lwd_token_rank import (  # noqa: E402
    LwdTokenRankEncoder,
)
from vllm_ascend.worker.lwd_edge_model.lwd_edge_model_runner import (  # noqa: E402
    select_token_batch,
)


def assert_round_trip(
    encoder: LwdTokenRankEncoder,
    logits: torch.Tensor,
    selected: torch.Tensor,
) -> torch.Tensor:
    original_logits = logits.clone()
    original_selected = selected.clone()
    ranks = encoder.encode(logits, selected)
    assert select_token_batch(logits, ranks.tolist()) == selected.tolist()
    assert torch.equal(logits, original_logits)
    assert torch.equal(selected, original_selected)
    return ranks


def make_runner() -> LwdCloudModelRunner:
    runner = LwdCloudModelRunner.__new__(LwdCloudModelRunner)
    runner._lwd_token_rank_encoder = LwdTokenRankEncoder()
    return runner


def test_constrained_rank_is_allowed_set_ordinal() -> None:
    encoder = LwdTokenRankEncoder()
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]]).repeat(4, 1)
    selected = torch.tensor([0, 2, 1, -1])
    allowed = torch.tensor([[0b0101], [0b0101], [0b0101], [0b0101]], dtype=torch.int32)

    codes = encoder.encode(logits, selected, allowed_bitmask=allowed)

    assert codes.tolist() == [-1, -2, torch.iinfo(torch.int32).min, 0]


def test_constrained_rank_materializes_mask_words_for_npu_shift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_rshift = torch.Tensor.__rshift__

    def npu_rshift(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if left.ndim == 3 and left.shape[-1] == 1 and right.numel() == 32:
            raise RuntimeError("NPU right shift does not broadcast RHS")
        return original_rshift(left, right)

    monkeypatch.setattr(torch.Tensor, "__rshift__", npu_rshift)
    codes = LwdTokenRankEncoder().encode(
        torch.tensor([[3.0, 2.0, 1.0, 0.0]]),
        torch.tensor([2]),
        allowed_bitmask=torch.tensor([[0b0101]], dtype=torch.int32),
    )

    assert codes.tolist() == [-2]


def test_full_mask_keeps_raw_rank() -> None:
    codes = LwdTokenRankEncoder().encode(
        torch.tensor([[3.0, 2.0, 1.0, 0.0]]),
        torch.tensor([2]),
        allowed_bitmask=torch.tensor([[-1]], dtype=torch.int32),
    )

    assert codes.tolist() == [2]


def test_every_candidate_in_tied_and_non_max_groups() -> None:
    encoder = LwdTokenRankEncoder()
    values = torch.tensor(
        [12.0, 10.0, 10.0, 10.0, -2.0, -2.0],
        dtype=torch.bfloat16,
    )
    selected = torch.arange(len(values))
    ranks = assert_round_trip(encoder, values.repeat(len(values), 1), selected)
    assert ranks.tolist() == list(range(len(values)))


def test_round_trip_many_quantized_ties() -> None:
    generator = torch.Generator().manual_seed(7)
    logits = torch.randint(-4, 5, (31, 257), generator=generator).to(torch.bfloat16)
    selected = torch.randint(0, 257, (31,), generator=generator)
    assert_round_trip(LwdTokenRankEncoder(), logits, selected)


def test_production_vocab_and_reported_tied_ids() -> None:
    logits = torch.zeros(1, 129280, dtype=torch.bfloat16)
    logits[0, 9213] = 42.75
    logits[0, 9828] = 42.75
    ranks = assert_round_trip(
        LwdTokenRankEncoder(),
        logits,
        torch.tensor([9828]),
    )
    assert ranks.tolist() == [1]


def test_masked_logits_and_all_equal_scores() -> None:
    logits = torch.tensor(
        [
            [float("-inf"), 1.0, 1.0, float("-inf")],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    ranks = assert_round_trip(
        LwdTokenRankEncoder(),
        logits,
        torch.tensor([3, 2]),
    )
    assert ranks.tolist() == [3, 2]


def test_rejected_slots_are_safe_and_vocab_index_is_reused() -> None:
    encoder = LwdTokenRankEncoder()
    logits = torch.tensor([[2.0, 2.0, 1.0]]).repeat(3, 1)
    ranks = encoder.encode(logits, torch.tensor([1, -1, 2]))
    assert ranks.tolist() == [1, 0, 2]
    cached = encoder.vocab_ids
    encoder.encode(logits[:1], torch.tensor([0]))
    assert encoder.vocab_ids is cached
    assert encoder.encode(torch.ones(1, 5), torch.tensor([4])).tolist() == [4]
    assert encoder.vocab_ids is not None
    assert encoder.vocab_ids.numel() == 5


def test_plain_collector_uses_deterministic_ranking() -> None:
    runner = make_runner()
    logits = torch.tensor([[10.0, 10.0, 0.0]]).repeat(2, 1)
    hidden = torch.arange(4).reshape(2, 2).float()
    selected = torch.tensor([[2], [0]])
    selection = runner._lwd_pack_plain_down_rows(
        hidden,
        logits,
        selected,
        np.array([True, True]),
        ["a", "b"],
    )
    assert selection is not None
    assert selection.ranks[0].tolist() == [2, 0]
    assert select_token_batch(logits, selection.ranks[0].tolist()) == [2, 0]


def test_plain_collector_encodes_constrained_rows_as_ordinals() -> None:
    runner = make_runner()
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]]).repeat(2, 1)
    hidden = torch.arange(4).reshape(2, 2).float()
    allowed = torch.tensor([[0b0101], [-1]], dtype=torch.int32)

    selection = runner._lwd_pack_plain_down_rows(
        hidden,
        logits,
        torch.tensor([[2], [2]]),
        np.array([True, True]),
        ["constrained", "plain"],
        allowed_bitmask=allowed,
    )

    assert selection is not None
    assert selection.ranks[0].tolist() == [-2, 2]


def test_spec_collector_maps_selected_rows_to_allowed_bitmask() -> None:
    runner = make_runner()
    runner._lwd_h2d_stage_i64 = torch.from_numpy
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]]).repeat(3, 1)
    hidden = torch.arange(6).reshape(3, 2).float()
    sampled = torch.tensor([[2, 0, -1]])
    allowed = torch.tensor([[0b0101], [0b1001], [-1]], dtype=torch.int32)
    indices = runner._lwd_prepare_spec_down_indices(
        hidden,
        SimpleNamespace(num_draft_tokens=[2]),
        np.array([True]),
        ["a"],
    )
    assert indices is not None
    indices = indices._replace(data=runner._lwd_h2d_stage_i64(indices.data))

    selection = runner._lwd_pack_spec_down_rows(
        hidden,
        logits,
        sampled,
        indices=indices,
        allowed_bitmask=allowed,
    )

    assert selection.ranks[0].tolist() == [-2, -1, 0]


def test_spec_collector_ranks_accepted_rows_and_masks_rejected_rows() -> None:
    runner = make_runner()
    runner._lwd_h2d_stage_i64 = torch.from_numpy
    logits = torch.tensor([[10.0, 10.0, 0.0]]).repeat(3, 1)
    hidden = torch.arange(6).reshape(3, 2).float()
    sampled = torch.tensor([[1, 2, -1]])
    indices = runner._lwd_prepare_spec_down_indices(
        hidden,
        SimpleNamespace(num_draft_tokens=[2]),
        np.array([True]),
        ["a"],
    )
    assert indices is not None
    indices = indices._replace(data=runner._lwd_h2d_stage_i64(indices.data))
    selection = runner._lwd_pack_spec_down_rows(hidden, logits, sampled, indices=indices)
    assert selection is not None
    assert selection.ranks[0].tolist() == [1, 2, 0]
    assert selection.counts_dev is not None
    assert selection.counts_dev.tolist() == [2]
    assert select_token_batch(logits[:2], selection.ranks[0][:2].tolist()) == [1, 2]
