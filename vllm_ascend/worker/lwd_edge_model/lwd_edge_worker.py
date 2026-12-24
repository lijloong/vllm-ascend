#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
"""LWD (layerwise disaggregated) LWD mode edge worker.

Dispatcher only: the edge data-plane compute (embed/unembed forward,
MM cache, tid2eid tables) lives on LwdEdgeModelRunner — same
worker↔runner division as native. The native per-step runner pipeline
stays dormant on the edge (LWD hijacks execute_model at the worker).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
from vllm.lwd_logger import lwd_logger
from vllm.v1.core.sched.output import LwdBatchType
from vllm.v1.lwd_control.lwd_control_diag import LwdControlDiag
from vllm.v1.outputs import ModelRunnerOutput

from vllm_ascend.worker.lwd_base_model.lwd_worker_base import LwdWorkerBase
from vllm_ascend.worker.lwd_edge_model.lwd_edge_execution import LwdEdgeExecutionMixin
from vllm_ascend.worker.lwd_edge_model.lwd_edge_model_runner import (
    LwdEdgeModelRunner,
)

if TYPE_CHECKING:
    from vllm.config.lwd import LwdConnectionId, LwdDPConnection
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.worker_base import CompilationTimes


def _resolve_lwd_edge_model_runner_cls(
    use_v2_model_runner: bool,
) -> type[LwdEdgeExecutionMixin]:
    if use_v2_model_runner:
        from vllm_ascend.worker.lwd_edge_model.v2.model_runner import (
            LwdEdgeModelRunnerV2,
        )

        return LwdEdgeModelRunnerV2
    return LwdEdgeModelRunner


class LwdEdgeWorker(LwdWorkerBase):
    """LWD edge worker: batch dispatch only (embed/unembed on the runner)."""

    def lwd_skip_down_recv_seqno(self, connection_id, seqno: int) -> None:
        """Skip a DOWN recv seqno in this worker's data-plane singleton."""
        from vllm_ascend.distributed.lwd_data_plane.lwd_types import LwdChannelType

        lwd_logger.info(
            "[Lwd][edge-worker] DOWN skip RPC entered connection=%s seqno=%d",
            connection_id,
            seqno,
        )
        self.comm_service.skip_seqno(
            LwdChannelType.DOWN, seqno, connection_id, op="recv"
        )
        lwd_logger.info(
            "[Lwd][edge-worker] DOWN skip RPC completed connection=%s seqno=%d",
            connection_id,
            seqno,
        )

    def init_device(self) -> None:
        # comm_service and group setup belong to the base init_device; see
        # LwdWorkerBase._init_lwd_data_plane。
        super().init_device()
        runner_cls = _resolve_lwd_edge_model_runner_cls(self.use_v2_model_runner)
        self.model_runner = runner_cls(
            self.vllm_config,
            self.device,
            worker=self,
        )
        self._init_lwd_data_plane()
        lwd_logger.info(
            "[lwd-edge] worker ready: duplex channels (UP/DOWN) initialized on global rank=%d",
            self.rank,
        )

    def lwd_build_runtime_connection(self, conn: LwdDPConnection) -> bool | None:
        """Build one discovered cloud connection on the Host endpoint rank."""
        if get_tensor_model_parallel_rank() != 0:
            return None
        from vllm_ascend.distributed.lwd_data_plane.host import lwd_host_channels

        result = lwd_host_channels.lwd_add_runtime_connection(conn)
        if result is True:
            self.comm_service.reset_connection(conn.connection_id)
        return result

    def lwd_wait_runtime_connection(self, connection_id: LwdConnectionId, timeout_s: float) -> bool | None:
        """Wait for both UCX directions; non-endpoint ranks have no IO to wait on."""
        if get_tensor_model_parallel_rank() != 0:
            return None
        from vllm_ascend.distributed.lwd_data_plane.host import lwd_host_channels

        return lwd_host_channels.lwd_wait_runtime_connection(connection_id, timeout_s)

    def lwd_remove_runtime_connection(self, connection_id: LwdConnectionId) -> bool | None:
        """Remove a quiesced connection; callers stop routing and abort it first."""
        from vllm_ascend.distributed.lwd_data_plane.host import lwd_host_channels

        if not lwd_host_channels.lwd_host_has_io():
            return None
        removed = lwd_host_channels.lwd_remove_runtime_connection(connection_id)
        self.comm_service.abort_connection(connection_id, RuntimeError("[LWD] dynamic connection was replaced"))
        return removed

    def shutdown(self) -> None:
        """Release channel FIFOs and HCCL groups before native teardown."""
        try:
            self.comm_service.shutdown(timeout=5.0)
            from vllm_ascend.distributed.lwd_data_plane.lwd_channels import (
                lwd_destroy_channels,
            )

            lwd_destroy_channels()
        finally:
            super().shutdown()

    def compile_or_warm_up_model(self) -> CompilationTimes:
        # The LWD edge's runtime forward is hijacked by the LWD flow
        # (execute_model only dispatches to the runner's embed/unembed
        # direct calls), so model-level warmup and cudagraph capture are
        # never used; and under the 0-layer topology a full forward would
        # fail unpacking at the final norm. Skip entirely.
        from vllm.v1.worker.worker_base import CompilationTimes

        lwd_logger.info("[lwd-edge] skip model warmup/capture (forward is hijacked by LWD)")
        return CompilationTimes(language_model=0.0, encoder=0.0)

    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        self.comm_service.poll_completions()
        lwd_batch = scheduler_output.lwd_batch
        # Per-request edge state lifecycle: when a request finishes (abort
        # included) drop its mm feature/encoder-output caches and its cached
        # Engram prompt to prevent cross-request leaks (the healthy path
        # already removed the mm caches once the chunk window passed all mm
        # segments; this is the backstop).
        if scheduler_output.finished_req_ids:
            self.model_runner.lwd_release_finished(set(scheduler_output.finished_req_ids))
        if lwd_batch is None:
            lwd_logger.debug("[lwd-edge] step carries no LWD batch; returning send watermarks")
            return self.model_runner._lwd_watermarked_output()

        batch_meta = lwd_batch.batch_meta
        if lwd_batch.batch_type == LwdBatchType.LWD_EMBED:
            lwd_logger.info(
                "[Lwd][edge-worker] EMBED seqno=%d reqs=%d tokens=%d has_mrope=%s",
                lwd_batch.seqno,
                len(batch_meta.req_ids),
                sum(len(token_ids) for token_ids in batch_meta.token_ids),
                batch_meta.has_mrope,
            )
            return self.model_runner.execute_lwd_embed(lwd_batch.seqno, batch_meta, scheduler_output)
        if lwd_batch.batch_type == LwdBatchType.LWD_UNEMBED:
            lwd_logger.info(
                "[Lwd][edge-worker] UNEMBED seqno=%d reqs=%d accepted=%d num_elements=%d",
                lwd_batch.seqno,
                len(batch_meta.req_ids),
                sum(batch_meta.num_accept_tokens),
                batch_meta.recv_num_elements,
            )
            result = self.model_runner.execute_lwd_unembed(lwd_batch.seqno, batch_meta)
            # [Lwd][eos-trace] Point C: log rows that declared accepted>0
            # yet received no token backfill (paired with edge-side point B
            # by down_seqno; accepted=0 rows legitimately produce no token
            # and are not counted as missing)
            LwdControlDiag.trace_worker_missing_rows(
                lwd_batch.seqno,
                list(batch_meta.req_ids),
                list(batch_meta.num_accept_tokens),
                list(getattr(result, "req_ids", None) or []),
                [list(t) for t in (getattr(result, "sampled_token_ids", None) or [])],
            )
            return result

        lwd_logger.debug(
            "[lwd-edge] unknown LWD batch type %r; returning send watermarks",
            lwd_batch.batch_type,
        )
        return self.model_runner._lwd_watermarked_output()
