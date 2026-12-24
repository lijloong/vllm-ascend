# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""LWD (edge-cloud) worker subclass.

All LWD worker-side logic lives here (moved out of ``worker.py``):
init bring-up of the duplex channels + recv managers, the EDGE_EMBED
dispatch hook, the cloud finished-flush, and the
DOWN send (draining the runner's per-step hidden payload + attaching
``lwd_c2e_meta`` to the ModelRunnerOutput).

Selected via ``parallel_config.worker_cls`` (see platform.py:
``vllm_ascend.worker.lwd_cloud_worker.LwdCloudWorker``) when
``lwd_config`` is set (LWD deployment).
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import torch
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tp_group,
)
from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_observability import lwd_observability
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

# ops must initialize before the model_runner chain, otherwise device_op
# and the ops package circularly import (mirrors worker.py's import order)
import vllm_ascend.ops  # noqa: F401
from vllm_ascend.distributed.lwd_data_plane.lwd_data_plane import lwd_get_data_plane
from vllm_ascend.distributed.lwd_data_plane.lwd_transfer_future import LwdTransferFuture
from vllm_ascend.distributed.lwd_data_plane.lwd_types import (
    ConnectionId,
    LwdChannelType,
    LwdLinkError,
    LwdTransferRequest,
    connection_from,
)
from vllm_ascend.worker.lwd_base_model.lwd_worker_base import LwdWorkerBase
from vllm_ascend.worker.lwd_cloud_model.lwd_cloud_model_runner import (
    LwdCloudModelRunner,
)
from vllm_ascend.worker.lwd_cloud_model.lwd_host_stage import (
    LwdHostStager,
    LwdHostStageSlotBusy,
)
from vllm_ascend.worker.lwd_hash.lwd_up_payload import LwdUpPayloadLayout

if TYPE_CHECKING:
    from typing import Any

    from vllm.distributed.device_communicators.shm_broadcast import Handle
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput

    from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import LwdRecvHintFields

# Early-recv thread loop tuning: MQ dequeue timeout, backoff sleep after a
# dequeue error, and the per-iteration sleep that caps CPU while the MQ
# reader window spins.
_LWD_EARLY_RECV_DEQUEUE_TIMEOUT_S = 0.0005
_LWD_EARLY_RECV_ERROR_SLEEP_S = 0.01
_LWD_EARLY_RECV_LOOP_SLEEP_S = 0.002
_LWD_EARLY_RECV_MAX_INFLIGHT = 2
_LWD_EARLY_RECV_MAX_PENDING_HINTS = 256
_LWD_EARLY_RECV_MAX_PENDING_REPORTS = 1024
_LWD_HOST_STAGE_SLOTS = 2
_LWD_SHUTDOWN_TIMEOUT_S = 5.0

# The wire-layer peer-restart hook (registered at channel build time, when
# no worker reference exists yet) reaches the endpoint worker through this
# module singleton.
_ENDPOINT_WORKER: LwdCloudWorker | None = None


def drop_endpoint_early_recv(connection: ConnectionId) -> None:
    """Hook target of the cloud's UP recv IO: drop one connection's
    early-recv ledger after its edge restarted."""
    worker = _ENDPOINT_WORKER
    if worker is None:
        lwd_logger.error("[LWD][pre-recv] early-recv drop MISS: no endpoint worker for %s", connection)
        return
    worker.drop_connection_early_recv(connection)


def _link_error_cause(exc: BaseException) -> LwdLinkError | None:
    """The transport link failure behind a future's RuntimeError wrapper,
    or None for application-level errors (protocol violations and the
    like), which keep the permanent failure path."""
    cause = exc.__cause__ if isinstance(exc, RuntimeError) else exc
    return cause if isinstance(cause, LwdLinkError) else None


class LwdCloudWorker(LwdWorkerBase):
    """LwdWorkerBase + LWD data-plane wiring (cloud side only).

    Selected by ``platform.py`` only when LWD is enabled on a cloud
    process; the data-plane wiring below runs unconditionally."""

    def init_device(self) -> None:
        self.model_config.enable_prompt_embeds = True
        super().init_device()
        self._lwd_down_next_seqno: dict[ConnectionId, int] = {}
        self._init_lwd_early_recv_state()
        if self.use_v2_model_runner:
            from vllm_ascend.worker.lwd_cloud_model.v2.model_runner import (
                LwdAscendCloudModelRunnerV2,
            )

            self.model_runner = LwdAscendCloudModelRunnerV2(self.vllm_config, self.device, worker=self)
        else:
            self.model_runner = LwdCloudModelRunner(self.vllm_config, self.device, worker=self)
        self._init_lwd_data_plane()
        import torch.distributed as dist

        lwd_config = self.vllm_config.lwd_config
        assert lwd_config is not None
        self._lwd_dynamic_membership = lwd_config.topology.dynamic_membership
        self._lwd_dp_idx = self.vllm_config.parallel_config.data_parallel_index
        self._lwd_connections = tuple(
            connection.connection_id
            for connection in lwd_config.connections
            if connection.connection_id.dp_idx == self._lwd_dp_idx
        )
        if not self._lwd_connections and not lwd_config.topology.dynamic_membership:
            raise RuntimeError(
                f"[Lwd][cloud-worker] no topology connection for cloud={lwd_config.instance.id} dp={self._lwd_dp_idx}"
            )
        global_rank = dist.get_rank()
        # One description of the UP main frame, shared with the edge: the
        # worker sizes and stages what the runner unpacks. Supersedes the
        # hash-only payload formula: this layout also carries the Engram
        # segment, which a V4.1 prompt needs.
        self._lwd_up_layout: LwdUpPayloadLayout = LwdUpPayloadLayout.from_hf_config(
            self.model_config.get_hidden_size(), self.model_config.hf_config
        )
        self._lwd_up_tail_sizes = self._lwd_up_layout.tail_sizes_per_token
        if lwd_config.topology.is_host_comm:
            # Host links terminate at the (PCP 0, TP 0) rank of this instance
            # world. Lazy import keeps the UCX stack out of the HCCL path.
            from vllm_ascend.distributed.lwd_data_plane.host import (
                lwd_dp_endpoint_rank,
            )

            self._lwd_up_src_ranks = {connection: lwd_dp_endpoint_rank() for connection in self._lwd_connections}
        else:
            from vllm.distributed.lwd import LwdParallelGroupsSpec

            spec = LwdParallelGroupsSpec.from_topology(lwd_config.topology)
            local = set(self._lwd_connections)
            self._lwd_up_src_ranks = {
                endpoints.connection_id: endpoints.cloud_rank
                for endpoints in spec.channel_endpoints
                if endpoints.connection_id in local
            }
            if set(self._lwd_up_src_ranks) != local:
                raise RuntimeError("[Lwd][cloud-worker] missing channel endpoint for a local connection")
        self._lwd_early_recv_connections = tuple(
            connection for connection in self._lwd_connections if self._lwd_up_src_ranks[connection] == global_rank
        )
        self._lwd_is_early_recv_endpoint = bool(self._lwd_early_recv_connections) or (
            lwd_config.topology.dynamic_membership
            and lwd_config.topology.is_host_comm
            and get_tensor_model_parallel_rank() == 0
        )
        self._lwd_up_hidden_size = self._lwd_up_layout.hidden_size
        if self._lwd_is_early_recv_endpoint:
            global _ENDPOINT_WORKER
            _ENDPOINT_WORKER = self
            self._lwd_init_lwd_host_stager()
            self._start_lwd_early_recv_thread()
        lwd_logger.info(
            "[Lwd][pre-recv] worker local_rank=%d global_rank=%d dp_idx=%d endpoint=%s hidden=%d",
            self.rank,
            global_rank,
            self._lwd_dp_idx,
            self._lwd_is_early_recv_endpoint,
            self._lwd_up_hidden_size,
        )
        if not self.use_v2_model_runner:
            self._register_lwd_prompt_embeds_provider()

    def _lwd_init_lwd_host_stager(self) -> None:
        """Create endpoint host staging with fixed limits."""
        self._early_recv_max_inflight = _LWD_EARLY_RECV_MAX_INFLIGHT
        max_numel = self._lwd_up_layout.numel(self.vllm_config.scheduler_config.max_num_batched_tokens)
        self._lwd_stager = LwdHostStager(device=str(self.device), slots=_LWD_HOST_STAGE_SLOTS, max_numel=max_numel)

    def load_model(self) -> None:
        """Log the real layer split after loading: layer count / first-last
        layer names / pp slicing args, so a half-model suspicion is decided
        at startup (full coverage from layer 0 = normal; halved or nonzero
        start = wrong pp slicing)."""
        super().load_model()
        # [layer-trace] Parity instrumentation (env-gated, zero overhead
        # when off): the cloud install point; edge and centralized share
        # the same code (see lwd_debug.lwd_layer_trace).
        from vllm_ascend.worker.lwd_debug.lwd_layer_trace import (
            install_lwd_layer_trace,
        )

        install_lwd_layer_trace(self.model_runner.get_model())
        model = self.model_runner.get_model()
        backbone = getattr(model, "model", model)
        layers = getattr(backbone, "layers", None) or getattr(backbone, "decoder_layers", None)
        pc = self.vllm_config.parallel_config
        layer_names = [
            n for n, _ in model.named_modules() if n.count("layers.") == 1 and n.endswith(tuple("0123456789"))
        ]
        lwd_logger.info(
            "[Lwd][cloud-model] loaded layers=%s first=%s last=%s "
            "(config pp=%d tp=%d, my rank=%d) — full load should cover every layer from 0",
            len(layers) if layers is not None else "?",
            layer_names[0] if layer_names else "?",
            layer_names[-1] if layer_names else "?",
            pc.pipeline_parallel_size,
            pc.tensor_parallel_size,
            self.rank,
        )

    # ------------------------------------------------------------------ #
    # Engine step wiring                                                  #
    # ------------------------------------------------------------------ #

    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        self._lwd_up_post_recvs(scheduler_output)

        if self._lwd_is_early_recv_endpoint:
            lwd_get_data_plane().wait_up_wire()

        # finished_req_ids releases runner and host-stage request state.
        if scheduler_output.finished_req_ids:
            self._lwd_cloud_flush_finished(scheduler_output.finished_req_ids)

        lwd_get_data_plane().poll_completions()  # lazy keepalive reap
        return super().execute_model(scheduler_output)

    def _lwd_up_post_recvs(self, scheduler_output: SchedulerOutput) -> None:
        """Apply abort notices carried by normal or abort-only scheduler batches."""
        from vllm.v1.core.sched.output import LwdBatchType

        batch = getattr(scheduler_output, "lwd_batch", None)
        if batch is None or batch.batch_type is not LwdBatchType.LWD_EMBED:
            return
        meta = batch.batch_meta
        if meta is None or self._lwd_stager is None:
            return
        connection = connection_from(meta)
        if connection not in self._lwd_early_recv_connections:
            # Only THIS branch is a drop: the carrier's connection is not
            # one of this worker's (the normal loop below processes its
            # own aborts and is not a drop).
            lwd_logger.error(
                "[LWD][cloud-worker] dropped abort notices reqs=%s: carrier connection=%s not in local connections=%s",
                list(meta.aborted_req_ids or ()),
                connection,
                list(self._lwd_early_recv_connections),
            )
            return
        for req_id in meta.aborted_req_ids or ():
            self._lwd_stager.abort_request(req_id)

    # ------------------------------------------------------------------ #
    # Early receive: comm thread (hint -> post recv -> report watermark) #
    # ------------------------------------------------------------------ #

    def _init_lwd_early_recv_state(self) -> None:
        """Initialize queued, submitted, and delivered UP receive state."""
        self._early_recv_max_inflight = _LWD_EARLY_RECV_MAX_INFLIGHT
        self._early_recv_futures: dict[tuple[ConnectionId, LwdChannelType, int], LwdTransferFuture] = {}
        self._early_recv_pending: dict[tuple[ConnectionId, LwdChannelType, int], dict[str, Any]] = {}
        self._early_recv_reserved: set[tuple[ConnectionId, LwdChannelType, int]] = set()
        self._early_recv_last_delivered: dict[ConnectionId, int] = {}
        # Done reports whose enqueue is deferred because the done MQ is
        # temporarily full. Each entry is ``(connection, seqno, payload)``;
        # flushed FIFO across connections on every report pass. Reports being
        # flushed still count against the same global bound.
        self._early_recv_report_pending: list[tuple[ConnectionId, int, Any]] = []
        self._early_recv_report_flushing: list[tuple[ConnectionId, int, Any]] = []
        self._lwd_down_send_futures: dict[ConnectionId, dict[int, LwdTransferFuture]] = {}
        self._lwd_down_send_retiring: list[tuple[ConnectionId, int, int, LwdTransferFuture]] = []
        self._early_recv_failed_connections: set[ConnectionId] = set()
        # Failed connections stay isolated; their terminal is emitted at most once.
        self._early_recv_terminal_reported: set[ConnectionId] = set()
        self._early_recv_terminal_io_errors: set[ConnectionId] = set()
        # A drop request takes effect logically on the caller, while only the
        # early-recv thread moves its futures aside and drains their D2H events.
        self._early_recv_dropping: set[ConnectionId] = set()
        self._early_recv_retiring: dict[tuple[ConnectionId, LwdChannelType, int], LwdTransferFuture] = {}
        self._early_recv_retire_seqnos: set[tuple[ConnectionId, LwdChannelType, int]] = set()
        self._early_recv_discarded: dict[tuple[ConnectionId, LwdChannelType, int], int] = {}
        self._lwd_owner_epochs: dict[ConnectionId, int] = {}
        self._lwd_op_owner_epochs: dict[tuple[ConnectionId, LwdChannelType, int], int] = {}
        self._early_recv_current_key: tuple[ConnectionId, LwdChannelType, int] | None = None
        self._early_recv_rr = 0
        self._early_recv_lock = threading.Lock()
        self._lwd_stager: LwdHostStager | None = None
        self._irecv_hint_mqs: dict[ConnectionId, Any] = {}
        self._irecv_done_mqs: dict[ConnectionId, Any] = {}
        self._lwd_early_recv_thread: threading.Thread | None = None
        self._lwd_early_recv_stop = threading.Event()

    def lwd_skip_up_recv_seqno(
        self, connection: ConnectionId, seqno: int
    ) -> bool | None:
        """Advance the UP receive FIFO past a seqno discarded by gap recovery."""
        if connection not in self._lwd_early_recv_connections:
            return None
        lwd_get_data_plane().skip_seqno(
            LwdChannelType.UP, seqno, connection, op="recv"
        )
        lwd_logger.info(
            "[LWD][pre-recv] skipped discarded UP seqno connection=%s seqno=%d",
            connection,
            seqno,
        )
        return True

    def lwd_set_connection_owner_epoch(self, connection: ConnectionId, epoch: int) -> None:
        """Start a new owner stream and isolate every old seqno ledger."""
        from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import (
            reset_irecv_watermark,
        )

        with self._early_recv_lock:
            previous_epoch = self._lwd_owner_epochs.get(connection)
            if previous_epoch == epoch:
                return
            old_epoch = previous_epoch if previous_epoch is not None else 0
            self._lwd_owner_epochs[connection] = epoch
            self._lwd_down_next_seqno[connection] = 0
            for seqno, future in self._lwd_down_send_futures.pop(connection, {}).items():
                key = (connection, LwdChannelType.DOWN, seqno)
                owner_epoch = self._lwd_op_owner_epochs.pop(key, old_epoch)
                self._lwd_down_send_retiring.append((connection, seqno, owner_epoch, future))
            if connection in getattr(self, "_lwd_early_recv_connections", ()):
                self._early_recv_drop_locked(connection)
            self._early_recv_reset_failure_locked(connection)
        # Deliberately propagate failures through collective_rpc: the engine
        # must refuse admission when its completion watermark was not reset.
        reset_irecv_watermark(connection)

    def _lwd_op_owner_epoch(
        self, connection: ConnectionId, channel: LwdChannelType, seqno: int
    ) -> int:
        return self._lwd_op_owner_epochs.get(
            (connection, channel, seqno), self._lwd_owner_epochs.get(connection, 0)
        )

    def _lwd_build_up_recv_request(
        self,
        fields: LwdRecvHintFields,
        recv_buffer: Any,
        stage_segments: list[tuple[Any, int, int]],
        ready_event: Any | None,
    ) -> LwdTransferRequest:
        """Build a staged UP receive with the exact hash-payload geometry."""
        return LwdTransferRequest(
            channel=LwdChannelType.UP,
            op="recv",
            dp_idx=fields.connection.dp_idx,
            edge_id=fields.connection.edge_id,
            cloud_id=fields.connection.cloud_id,
            num_elements=self._lwd_up_layout.numel(fields.num_tokens),
            seqno=fields.seqno,
            aux_num_elements=fields.aux_rows * 3,
            recv_buffer=recv_buffer,
            recv_buffer_ready_event=ready_event,
            stage_segments=stage_segments,
        )

    def _start_lwd_early_recv_thread(self) -> None:
        """Rebuild the hint MQ reader, create the done MQ writer, and start
        the early-recv comm thread.

        One log line before and after the thread start: "starting" before
        (proof this code ran) and "up" from inside the thread body after
        setting the device (proof the thread is alive). Only the first
        line = the thread died during device setup (traceback on stderr);
        both lines but no SUBMIT = no hints arrived (hint MQ not attached;
        the log will say attached/none).
        """
        from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import (
            attach_hint_mq,
            create_report_mq,
        )

        connections = getattr(self, "_lwd_early_recv_connections", ())
        for connection in connections:
            self._irecv_hint_mqs[connection] = attach_hint_mq(connection)
            self._irecv_done_mqs[connection] = create_report_mq()
        # The engine fetches this MQ's handle through
        # lwd_early_recv_done_handle over collective_rpc once the executor
        # is up, so the vllm executor stays free of LWD plumbing.
        lwd_logger.info(
            "[Lwd][pre-recv] comm thread starting rank=%d hint MQ=%s",
            self.rank,
            "attached" if any(mq is not None for mq in self._irecv_hint_mqs.values()) else "none",
        )
        self._lwd_early_recv_thread = threading.Thread(
            target=self._lwd_early_recv_loop,
            name="lwd-early-recv",
            daemon=True,
        )
        self._lwd_early_recv_thread.start()

    def lwd_early_recv_done_handle(self, connection_id: ConnectionId) -> Handle | None:
        """Handle of one connection's done MQ, for the engine reader."""
        done_mq = self._irecv_done_mqs.get(connection_id)
        if done_mq is None:
            return None
        return done_mq.export_handle()

    def lwd_attach_runtime_connection_mqs(
        self, connection_id: ConnectionId, hint_handle_str: str | None = None
    ) -> Handle | None:
        """Attach one dynamic connection's MQs on the early-recv endpoint."""
        if not getattr(self, "_lwd_is_early_recv_endpoint", False):
            return None
        if connection_id in self._irecv_hint_mqs:
            done_mq = self._irecv_done_mqs.get(connection_id)
            if done_mq is not None:
                return done_mq.export_handle()
            return None
        from vllm.distributed.device_communicators.shm_broadcast import (
            MessageQueue,
        )

        from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import (
            _decode_handle,
            create_report_mq,
        )

        if hint_handle_str is None:
            return None
        hint_mq = MessageQueue.create_from_handle(_decode_handle(hint_handle_str), 0)
        done_mq = create_report_mq()
        self._irecv_hint_mqs[connection_id] = hint_mq
        self._irecv_done_mqs[connection_id] = done_mq
        return done_mq.export_handle()

    def lwd_build_runtime_connection(self, conn: Any) -> bool | None:
        """Build one connection's UCX pair and extend every local TP rank."""
        from vllm_ascend.distributed.lwd_data_plane.host import lwd_host_channels

        connection_id = conn.connection_id
        if connection_id.dp_idx != self._lwd_dp_idx:
            return None
        if connection_id not in self._lwd_connections:
            self._lwd_connections = (*self._lwd_connections, connection_id)
            if hasattr(self, "_lwd_up_src_ranks"):
                # Host comm maps every connection to the DP's (PCP 0, TP 0) rank.
                self._lwd_up_src_ranks[connection_id] = lwd_host_channels.lwd_dp_endpoint_rank()

        if not (lwd_host_channels.lwd_host_has_io() or lwd_host_channels.lwd_host_has_listener(self._lwd_dp_idx)):
            return None
        result = lwd_host_channels.lwd_add_runtime_connection(conn)
        if result is True and connection_id not in self._lwd_early_recv_connections:
            self._lwd_early_recv_connections = (
                *self._lwd_early_recv_connections,
                connection_id,
            )
        return result

    def lwd_wait_runtime_connection(self, connection_id: ConnectionId, timeout_s: float) -> bool | None:
        """Wait on the endpoint that owns this DP's Host IO pair."""
        if connection_id.dp_idx != self._lwd_dp_idx:
            return None
        if not getattr(self, "_lwd_is_early_recv_endpoint", False):
            return None
        from vllm_ascend.distributed.lwd_data_plane.host import lwd_host_channels

        return lwd_host_channels.lwd_wait_runtime_connection(connection_id, timeout_s)

    def lwd_remove_runtime_connection(
        self, connection_id: ConnectionId, timeout_s: float = _LWD_SHUTDOWN_TIMEOUT_S
    ) -> bool | None:
        """Close old IO before safely releasing its staged device buffers."""
        if connection_id.dp_idx != self._lwd_dp_idx:
            return None
        if getattr(self, "_lwd_is_early_recv_endpoint", False):
            self.drop_connection_early_recv(connection_id)
            from vllm_ascend.distributed.lwd_data_plane.host import lwd_host_channels

            lwd_host_channels.lwd_remove_runtime_connection(connection_id)
            lwd_get_data_plane().abort_connection(
                connection_id,
                RuntimeError("[LWD] dynamic connection was replaced"),
            )
            thread = self._lwd_early_recv_thread
            deadline = time.monotonic() + timeout_s
            while connection_id in self._early_recv_dropping:
                if thread is None or not thread.is_alive():
                    self._early_recv_drain_retiring()
                if connection_id not in self._early_recv_dropping:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"[LWD] early receive did not drain: {connection_id}")
                time.sleep(0.001)
            for mqs in (self._irecv_hint_mqs, self._irecv_done_mqs):
                mq = mqs.pop(connection_id, None)
                if mq is not None:
                    mq.shutdown()
        with self._early_recv_lock:
            self._lwd_owner_epochs.pop(connection_id, None)
            for key in tuple(self._lwd_op_owner_epochs):
                if key[0] == connection_id:
                    self._lwd_op_owner_epochs.pop(key, None)
            self._early_recv_reset_failure_locked(connection_id)
        from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import (
            reset_irecv_watermark,
        )

        reset_irecv_watermark(connection_id)
        self._lwd_connections = tuple(item for item in self._lwd_connections if item != connection_id)
        self._lwd_early_recv_connections = tuple(
            item for item in self._lwd_early_recv_connections if item != connection_id
        )
        self._lwd_up_src_ranks.pop(connection_id, None)
        self._lwd_down_next_seqno.pop(connection_id, None)
        return True if getattr(self, "_lwd_is_early_recv_endpoint", False) else None

    def lwd_reset_peer_connection(self, connection_id: ConnectionId) -> bool | None:
        """Reset both UP and DOWN FIFOs at the accepted session boundary.

        Only the endpoint worker owning early receive acts; other TP ranks
        return None. Logical invalidation happens before the data-plane reset
        so no old hint can be submitted between the two steps.
        """
        if connection_id not in self._lwd_early_recv_connections:
            return None
        with self._early_recv_lock:
            self._early_recv_drop_locked(connection_id)
            self._early_recv_reset_failure_locked(connection_id)
        lwd_get_data_plane().reset_connection(connection_id)
        from vllm_ascend.distributed.lwd_data_plane.host import lwd_host_channels

        lwd_host_channels.lwd_reset_peer_connection(connection_id)
        lwd_logger.info(
            "[LWD][pre-recv] peer session reset connection=%s",
            connection_id,
        )
        return True

    def _lwd_early_recv_loop(self) -> None:
        """Comm thread body: take hints -> pre-post recvs; poll futures ->
        report completions.

        It only does four featherweight things: ``dequeue`` /
        ``submit_recv`` / ``future.done()`` / ``enqueue`` — it never
        ``wait()``s any future and never touches the model, so it cannot
        conflict with the busy loop's HCCL usage (an irecv on one side of
        a channel plus a cross-thread wait on the other is disallowed by
        HCCL).
        """
        # The current device is thread-local state; the comm thread must
        # set it once itself (or the irecv lands on card 0)
        torch.npu.set_device(self.device)
        lwd_logger.info(
            "[Lwd][pre-recv] comm thread up rank=%d device=%s hint MQ=%s",
            self.rank,
            self.device,
            "attached" if any(mq is not None for mq in self._irecv_hint_mqs.values()) else "none",
        )
        while not self._lwd_early_recv_stop.is_set():
            if lwd_observability.enabled:
                lwd_observability.heartbeat(
                    "pre_recv",
                    state=(
                        f"pending={len(self._early_recv_pending)} "
                        f"inflight={len(self._early_recv_futures)} "
                        f"failed={len(self._early_recv_failed_connections)}"
                    ),
                )
            # Per-iteration snapshot: runtime-added connections (C-4)
            # join the loop on the next tick. tuple(dict.items())
            # completes in C — a Python-level iteration would raise on
            # the engine thread's concurrent insert.
            hint_mqs = dict(tuple(self._irecv_hint_mqs.items()))
            hint_mqs = {connection: mq for connection, mq in hint_mqs.items() if mq is not None}
            for connection, hint_mq in hint_mqs.items():
                if connection in self._early_recv_failed_connections:
                    continue
                try:
                    hint = hint_mq.dequeue(timeout=_LWD_EARLY_RECV_DEQUEUE_TIMEOUT_S)
                    self.start_early_irecv(hint, connection_id=connection)
                except TimeoutError:
                    continue
                except Exception as exc:
                    self._lwd_route_early_recv_error(connection, self._early_recv_error_seqno(connection), exc)
                    time.sleep(_LWD_EARLY_RECV_ERROR_SLEEP_S)
            try:
                self._report_irecv_completions()
            except Exception as exc:
                key = self._early_recv_current_key
                if key is not None:
                    connection = key[0]
                    self._lwd_route_early_recv_error(connection, self._early_recv_error_seqno(connection), exc)
                else:
                    # No active connection to attribute the failure to:
                    # raising would kill the whole early-recv loop thread,
                    # and inventing a connection would misroute the
                    # verdict — log it and let the loop keep serving.
                    lwd_logger.error(
                        "[LWD][cloud-worker] early-recv completion report failed with no active connection: %r",
                        exc,
                    )
            if (
                hint_mqs
                and all(connection in self._early_recv_failed_connections for connection in hint_mqs)
                and not self._early_recv_dropping
                and not self._lwd_dynamic_membership
            ):
                # Best-effort delivery of anything a fail path just queued
                # during the tail flush (error reports included) before the
                # comm thread exits for good; a full MQ simply leaves those
                # reports undelivered.
                self._lwd_flush_pending_reports()
                return
            # The ring's read side sched_yield-spins within the
            # just-read window (busy_loop_s=1s), so a 0.5ms timeout alone
            # does not cap the CPU — this sleep does; the cost is ~2ms of
            # added visibility latency on hints and watermarks each.
            time.sleep(_LWD_EARLY_RECV_LOOP_SLEEP_S)

    def _early_recv_error_seqno(self, connection: ConnectionId) -> int:
        key = self._early_recv_current_key
        if key is not None and key[0] == connection:
            return key[2]
        candidates = [
            key[2]
            for key in (*self._early_recv_futures, *self._early_recv_reserved, *self._early_recv_pending)
            if key[0] == connection
        ]
        return min(candidates) if candidates else -1

    def _early_recv_reset_failure_locked(self, connection: ConnectionId) -> None:
        """Re-arm terminal reporting only at an accepted session boundary."""
        self._early_recv_failed_connections.discard(connection)
        self._early_recv_terminal_reported.discard(connection)
        self._early_recv_terminal_io_errors.discard(connection)

    def _early_recv_drop_locked(self, connection: ConnectionId) -> None:
        """Invalidate one connection's logical ledger; caller holds the lock."""
        self._early_recv_dropping.add(connection)
        for key in list(self._early_recv_pending):
            if key[0] == connection:
                self._early_recv_pending.pop(key, None)
        self._early_recv_report_pending = [
            item
            for item in self._early_recv_report_pending
            if item[0] != connection
        ]
        self._early_recv_report_flushing = [
            item
            for item in self._early_recv_report_flushing
            if item[0] != connection
        ]
        self._early_recv_last_delivered.pop(connection, None)

    def drop_connection_early_recv(self, connection: ConnectionId) -> None:
        """Invalidate a restarted peer now and defer physical cleanup to the
        early-recv thread, which drains every old staged receive first."""
        with self._early_recv_lock:
            self._early_recv_drop_locked(connection)
        lwd_logger.error(
            "[LWD][pre-recv] early-recv ledger drop pending connection=%s (peer restarted)",
            connection,
        )

    def _early_recv_drain_retiring(self) -> None:
        """Release dropped receives only after their D2H events have drained.

        This method and the permanent-failure path run on the early-recv
        thread (unit tests may call them synchronously). In particular, a
        reserved submission is a cleanup barrier: its future may appear after
        request, and is retired by ``_early_recv_pump`` instead of re-entering
        the active ledger.
        """
        stager = self._lwd_stager
        if stager is None:
            return
        ready: list[tuple[ConnectionId, list[LwdTransferFuture]]] = []
        with self._early_recv_lock:
            for key, future in list(self._early_recv_futures.items()):
                if key[0] in self._early_recv_dropping:
                    self._early_recv_futures.pop(key, None)
                    self._early_recv_retiring[key] = future
            for connection in tuple(self._early_recv_dropping):
                if any(key[0] == connection for key in self._early_recv_reserved):
                    continue
                futures = [future for key, future in self._early_recv_retiring.items() if key[0] == connection]
                try:
                    if not all(future.staged_done(fail_closed=True) for future in futures):
                        continue
                except Exception:
                    # A failed query is not proof of D2H completion: retain the
                    # owner and retry rather than exposing a potentially busy slot.
                    lwd_logger.exception(
                        "[LWD][pre-recv] failed to poll retiring receives connection=%s",
                        connection,
                    )
                    continue
                ready.append((connection, futures))

        for connection, futures in ready:
            try:
                for future in futures:
                    future.release_device_tensor()
                stager.abandon_connection(connection)
            except Exception:
                # Keep both dropping and retiring state intact (fail closed).
                lwd_logger.exception(
                    "[LWD][pre-recv] failed to drain retiring receives connection=%s",
                    connection,
                )
                continue
            with self._early_recv_lock:
                for key in list(self._early_recv_retiring):
                    if key[0] == connection:
                        self._early_recv_retiring.pop(key, None)
                self._early_recv_dropping.discard(connection)
                if self._early_recv_current_key is not None and self._early_recv_current_key[0] == connection:
                    self._early_recv_current_key = None
            lwd_logger.error("[LWD][pre-recv] early-recv retiring drain complete connection=%s", connection)
        self._early_recv_drain_seqno_retiring()

    def _early_recv_drain_seqno_retiring(self) -> None:
        """Release individually discarded batches after their device events drain."""
        stager = self._lwd_stager
        if stager is None:
            return
        ready = []
        with self._early_recv_lock:
            for key in tuple(self._early_recv_retire_seqnos):
                if key in self._early_recv_reserved:
                    continue
                future = self._early_recv_futures.pop(key, None)
                if future is None:
                    future = self._early_recv_retiring.get(key)
                else:
                    self._early_recv_retiring[key] = future
                if future is not None:
                    try:
                        if not future.staged_done(fail_closed=True):
                            continue
                    except Exception:
                        lwd_logger.exception("[LWD][pre-recv] failed to poll discarded seqno=%s", key)
                        continue
                ready.append((key, future))
        for (connection, _channel, seqno), future in ready:
            key = (connection, _channel, seqno)
            try:
                if future is not None:
                    future.release_device_tensor()
                stager.abandon((connection, seqno))
            except Exception:
                lwd_logger.exception("[LWD][pre-recv] failed to abandon discarded seqno=%s", key)
                continue
            with self._early_recv_lock:
                self._early_recv_retiring.pop(key, None)
                self._early_recv_retire_seqnos.discard(key)

    def _lwd_route_early_recv_error(
        self,
        connection: ConnectionId,
        seqno: int,
        exc: Exception,
        owner_epoch: int | None = None,
    ) -> None:
        """Keep one op failure at seqno scope unless the transport is broken."""
        if _link_error_cause(exc) is not None:
            self._lwd_link_error_early_recv(connection, seqno, exc, owner_epoch)
        elif seqno >= 0:
            self._lwd_contain_seqno_early_recv(connection, seqno, exc, owner_epoch)
        else:
            self._lwd_fail_early_recv_connection(connection, seqno, exc)

    def _early_recv_overflow_victim_locked(
        self, connection: ConnectionId
    ) -> tuple[ConnectionId, int] | None:
        """Choose the largest backlog owner, breaking ties against the reporter."""
        counts: dict[ConnectionId, int] = {}
        first_seqnos: dict[ConnectionId, int] = {}
        for queued_connection, seqno, _payload in (
            *self._early_recv_report_pending,
            *self._early_recv_report_flushing,
        ):
            if queued_connection in self._early_recv_failed_connections:
                continue
            counts[queued_connection] = counts.get(queued_connection, 0) + 1
            first_seqnos.setdefault(queued_connection, seqno)
        if not counts:
            return None
        victim = max(
            counts,
            key=lambda queued_connection: (
                counts[queued_connection],
                queued_connection != connection,
            ),
        )
        return victim, first_seqnos[victim]

    def _lwd_queue_reports(
        self,
        reports: list[tuple[ConnectionId, int, Any]],
        complete_key: tuple[ConnectionId, LwdChannelType, int] | None = None,
    ) -> int | None:
        """Atomically queue one report group, failing backlog owners on overflow."""
        connection, seqno, _payload = reports[0]
        while True:
            with self._early_recv_lock:
                if (
                    connection in self._early_recv_failed_connections
                    or connection in self._early_recv_dropping
                ):
                    return None
                queued = len(self._early_recv_report_pending) + len(
                    self._early_recv_report_flushing
                )
                if len(reports) <= _LWD_EARLY_RECV_MAX_PENDING_REPORTS and (
                    queued + len(reports) <= _LWD_EARLY_RECV_MAX_PENDING_REPORTS
                ):
                    if complete_key is not None:
                        self._early_recv_futures.pop(complete_key, None)
                        self._early_recv_last_delivered[connection] = complete_key[2]
                    self._early_recv_report_pending.extend(reports)
                    return queued
                victim = self._early_recv_overflow_victim_locked(connection)
            error = BufferError(
                f"early-recv report queue full "
                f"({_LWD_EARLY_RECV_MAX_PENDING_REPORTS}); cannot queue "
                f"{len(reports)} reports for connection={connection} seqno={seqno}"
            )
            if victim is None or victim[0] == connection:
                self._lwd_fail_early_recv_connection(connection, seqno, error)
                return None
            self._lwd_fail_early_recv_connection(victim[0], victim[1], error)

    def _lwd_link_error_early_recv(
        self,
        connection: ConnectionId,
        seqno: int,
        exc: Exception,
        owner_epoch: int | None = None,
    ) -> None:
        """A real transport break retires only this connection's old epoch."""
        lwd_logger.error(
            "[LWD][pre-recv] link error connection=%s seqno=%d: %r (transient)",
            connection,
            seqno,
            exc,
        )
        epoch = owner_epoch
        if epoch is None:
            epoch = self._lwd_op_owner_epochs.get((connection, LwdChannelType.UP, seqno))
        if epoch is None:
            epoch = self._lwd_op_owner_epochs.get((connection, LwdChannelType.DOWN, seqno))
        if epoch is None:
            epoch = self._lwd_owner_epochs.get(connection, 0)
        if epoch == self._lwd_owner_epochs.get(connection, 0):
            self.drop_connection_early_recv(connection)
        done_mq = self._irecv_done_mqs.get(connection)
        if done_mq is None:
            return
        try:
            done_mq.enqueue((connection, "link_error", seqno, epoch, repr(exc)))
        except Exception:
            lwd_logger.exception("[LWD][pre-recv] failed to report link error connection=%s", connection)

    def _lwd_contain_seqno_early_recv(
        self,
        connection: ConnectionId,
        seqno: int,
        exc: Exception,
        owner_epoch: int | None = None,
    ) -> None:
        """Invalidate one UP batch while preserving every other connection seqno."""
        key = (connection, LwdChannelType.UP, seqno)
        with self._early_recv_lock:
            if owner_epoch is None:
                epoch = self._lwd_op_owner_epochs.pop(
                    key, self._lwd_owner_epochs.get(connection, 0)
                )
            else:
                epoch = owner_epoch
                if self._lwd_op_owner_epochs.get(key) == epoch:
                    self._lwd_op_owner_epochs.pop(key, None)
            self._early_recv_discarded[key] = epoch
            pending = self._early_recv_pending.get(key)
            if pending is not None and int(pending.get("owner_epoch", 0)) == epoch:
                self._early_recv_pending.pop(key, None)
            self._early_recv_report_pending = [
                item
                for item in self._early_recv_report_pending
                if item[0] != connection or item[1] != seqno
            ]
            self._early_recv_retire_seqnos.add(key)
            if key not in self._early_recv_reserved:
                future = self._early_recv_futures.pop(key, None)
                if future is not None:
                    self._early_recv_retiring[key] = future
        report = (
            connection,
            "op_error",
            LwdChannelType.UP.value,
            seqno,
            epoch,
            repr(exc),
        )
        if self._lwd_queue_reports([(connection, seqno, report)]) is None:
            return
        try:
            lwd_get_data_plane().skip_seqno(LwdChannelType.UP, seqno, connection, op="recv")
        except Exception:
            lwd_logger.exception("[LWD][pre-recv] failed to tombstone seqno connection=%s", connection)
        lwd_logger.error(
            "[LWD][pre-recv] contained UP op error connection=%s seqno=%d epoch=%d: %r",
            connection,
            seqno,
            epoch,
            exc,
        )
        self._early_recv_drain_retiring()

    def _lwd_contain_down_send(
        self,
        connection: ConnectionId,
        seqno: int,
        exc: Exception,
        owner_epoch: int | None = None,
    ) -> None:
        """Report one DOWN batch without touching UP early-recv state."""
        key = (connection, LwdChannelType.DOWN, seqno)
        with self._early_recv_lock:
            if connection in self._early_recv_failed_connections:
                return
            if owner_epoch is None:
                epoch = self._lwd_op_owner_epochs.pop(
                    key, self._lwd_owner_epochs.get(connection, 0)
                )
            else:
                epoch = owner_epoch
                if self._lwd_op_owner_epochs.get(key) == epoch:
                    self._lwd_op_owner_epochs.pop(key, None)
        report = (
            connection,
            "op_error",
            LwdChannelType.DOWN.value,
            seqno,
            epoch,
            repr(exc),
        )
        if self._lwd_queue_reports([(connection, seqno, report)]) is None:
            return
        lwd_logger.error(
            "[LWD][pre-recv] contained DOWN op error connection=%s seqno=%d epoch=%d: %r",
            connection,
            seqno,
            epoch,
            exc,
        )

    def _lwd_fail_connection_state(
        self, connection: ConnectionId, seqno: int, exc: Exception
    ) -> None:
        lwd_observability.request_snapshot(
            f"PRE_RECV_FAILURE connection={connection} seqno={seqno}"
        )
        with self._early_recv_lock:
            if connection in self._early_recv_failed_connections:
                return
            self._early_recv_failed_connections.add(connection)
            self._early_recv_drop_locked(connection)
        try:
            lwd_get_data_plane().abort_connection(connection, exc)
        except Exception:
            lwd_logger.exception(
                "[Lwd][pre-recv] failed to clean data plane connection=%s",
                connection,
            )
        lwd_logger.exception(
            "[Lwd][pre-recv] connection failed connection=%s seqno=%d",
            connection,
            seqno,
        )

    def _lwd_fail_early_recv_connection(
        self, connection: ConnectionId, seqno: int, exc: Exception
    ) -> None:
        """Permanently isolate failed peers without recursive overflow cascades."""
        failures = [(connection, seqno, exc)]
        while failures:
            connection, seqno, exc = failures.pop()
            with self._early_recv_lock:
                if connection in self._early_recv_terminal_reported:
                    continue
            self._lwd_fail_connection_state(connection, seqno, exc)
            if self._irecv_done_mqs.get(connection) is None:
                continue
            with self._early_recv_lock:
                if connection in self._early_recv_terminal_reported:
                    continue
                queued = len(self._early_recv_report_pending) + len(
                    self._early_recv_report_flushing
                )
                if queued < _LWD_EARLY_RECV_MAX_PENDING_REPORTS:
                    self._early_recv_report_pending.append(
                        (connection, seqno, (connection, "error", seqno, repr(exc)))
                    )
                    self._early_recv_terminal_reported.add(connection)
                    continue
                victim = self._early_recv_overflow_victim_locked(connection)
            if victim is None:
                lwd_logger.error(
                    "[LWD][pre-recv] terminal report capacity exhausted "
                    "connection=%s seqno=%d",
                    connection,
                    seqno,
                )
                continue
            # Retry this terminal after the backlog owner is cleaned. An explicit
            # stack bounds Python call depth even when many connections overflow.
            failures.append((connection, seqno, exc))
            failures.append((victim[0], victim[1], exc))
        self._early_recv_drain_retiring()

    def start_early_irecv(
        self,
        hint: dict[str, Any],
        connection_id: ConnectionId,
    ) -> None:
        """Queue one validated UP hint and submit it when capacity allows."""
        from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import hint_fields

        fields = hint_fields(hint)
        if fields is None or fields.connection != connection_id or hint.get("channel") is not LwdChannelType.UP:
            try:
                seqno = int(hint.get("seqno", -1)) if isinstance(hint, dict) else -1
            except (TypeError, ValueError):
                seqno = -1
            self._lwd_fail_early_recv_connection(
                connection_id,
                seqno,
                ValueError(f"malformed UP receive hint: {hint!r}"),
            )
            return
        from vllm.distributed.lwd.lwd_payload_scrambler import (
            lwd_register_scramble_peer,
        )

        # The hint carries the peer's (session, boot) generation pair from
        # the engine process; refreshing this process-local scrambler here
        # (idempotent, same pair on every hint of the connection) is what
        # lets the v4 seed gate pass inside this TP worker process, whose
        # UP receives and DOWN sends both derive seeds.
        lwd_register_scramble_peer(
            fields.connection,
            session_id=fields.session_id,
            boot_id=fields.boot_id,
        )
        key = (fields.connection, LwdChannelType.UP, fields.seqno)
        with self._early_recv_lock:
            if fields.owner_epoch != self._lwd_owner_epochs.get(fields.connection, 0):
                return
            if fields.connection in self._early_recv_failed_connections:
                return
            dropping = fields.connection in self._early_recv_dropping
            if key in self._early_recv_pending:
                return
            if not dropping and (
                fields.seqno <= self._early_recv_last_delivered.get(fields.connection, -1)
                or key in self._early_recv_futures
                or key in self._early_recv_reserved
            ):
                return
            # A discarded seqno is tombstoned only for its owner epoch.
            owner_epoch = fields.owner_epoch
            if self._early_recv_discarded.get(key) == owner_epoch:
                return
            pending_hints = sum(
                queued_key[0] == fields.connection
                for queued_key in self._early_recv_pending
            )
            if pending_hints >= _LWD_EARLY_RECV_MAX_PENDING_HINTS:
                overflow = True
            else:
                overflow = False
                self._lwd_op_owner_epochs[key] = owner_epoch
                # A new session may reuse old sequence numbers while the old D2H
                # receives drain. Keep its hint queued, but never submit it yet.
                self._early_recv_pending[key] = hint
        if overflow:
            self._lwd_fail_early_recv_connection(
                fields.connection,
                fields.seqno,
                BufferError(
                    f"early-recv hint queue full for connection={fields.connection} "
                    f"({_LWD_EARLY_RECV_MAX_PENDING_HINTS})"
                ),
            )
            return
        self._early_recv_pump()

    def _lwd_submit_early_recv(self, fields: LwdRecvHintFields) -> LwdTransferFuture:
        """Plan host destinations, allocate a device slot, and submit one receive."""
        stager = self._lwd_stager
        assert stager is not None
        numel = self._lwd_up_layout.numel(fields.num_tokens)
        stage_key = (fields.connection, fields.seqno)
        recv_buffer, slot = stager.allocate(stage_key, numel)
        segments = stager.plan_recv_segments(
            seqno=stage_key,
            numel=numel,
            hidden_size=self._lwd_up_hidden_size,
            req_ids=fields.req_ids,
            num_tokens_per_req=fields.rows,
            prompt_lens=fields.prompt_lens,
            row_base=fields.prompt_offsets,
            tail_sizes=self._lwd_up_tail_sizes,
            refills=fields.refills,
            prefix_nonces=fields.prefix_nonces,
        )
        request = self._lwd_build_up_recv_request(fields, recv_buffer, segments, stager.allocation_event(slot))
        return lwd_get_data_plane().submit_recv(request)

    def _early_recv_quota(self, connections: list[ConnectionId]) -> int:
        """Soft per-connection share; unused capacity remains work conserving."""
        if not connections:
            return self._early_recv_max_inflight
        return max(1, (self._early_recv_max_inflight + len(connections) - 1) // len(connections))

    def _pick_pending_locked(
        self, blocked: set[ConnectionId]
    ) -> tuple[tuple[ConnectionId, LwdChannelType, int], dict[str, Any]] | None:
        """Pick one connection head fairly, preferring its soft quota."""
        by_connection: dict[ConnectionId, list[tuple[ConnectionId, LwdChannelType, int]]] = {}
        for key in self._early_recv_pending:
            by_connection.setdefault(key[0], []).append(key)
        connections = sorted(
            connection
            for connection in by_connection
            if connection not in blocked
            and connection not in self._early_recv_dropping
            and connection not in self._early_recv_failed_connections
        )
        if not connections:
            return None
        quota = self._early_recv_quota(connections)
        start = self._early_recv_rr % len(connections)
        ordered = connections[start:] + connections[:start]
        counts: dict[ConnectionId, int] = {connection: 0 for connection in connections}
        for connection, _channel, _seqno in (*self._early_recv_futures, *self._early_recv_reserved):
            counts[connection] = counts.get(connection, 0) + 1
        selected = next((connection for connection in ordered if counts.get(connection, 0) < quota), None)
        if selected is None:
            selected = ordered[0]
        key = min(by_connection[selected], key=lambda item: item[2])
        self._early_recv_rr = (connections.index(selected) + 1) % len(connections)
        return key, self._early_recv_pending[key]

    def _early_recv_pump(self) -> None:
        """Reserve under lock, then submit independent FIFOs without cross-connection HOL blocking."""
        from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import hint_fields

        blocked: set[ConnectionId] = set()
        while True:
            with self._early_recv_lock:
                if len(self._early_recv_futures) + len(self._early_recv_reserved) >= self._early_recv_max_inflight:
                    return
                picked = self._pick_pending_locked(blocked)
                if picked is None:
                    return
                key, hint = picked
                fields = hint_fields(hint)
                assert fields is not None
                self._early_recv_pending.pop(key)
                self._early_recv_reserved.add(key)
                self._early_recv_current_key = key
            try:
                future = self._lwd_submit_early_recv(fields)
            except LwdHostStageSlotBusy:
                with self._early_recv_lock:
                    self._early_recv_reserved.discard(key)
                    if (
                        fields.connection not in self._early_recv_failed_connections
                        and fields.connection not in self._early_recv_dropping
                    ):
                        self._early_recv_pending[key] = hint
                    if self._early_recv_current_key == key:
                        self._early_recv_current_key = None
                blocked.add(fields.connection)
                continue
            except Exception as exc:
                with self._early_recv_lock:
                    self._early_recv_reserved.discard(key)
                    if self._early_recv_current_key == key:
                        self._early_recv_current_key = None
                self._lwd_route_early_recv_error(fields.connection, fields.seqno, exc, fields.owner_epoch)
                blocked.add(fields.connection)
                continue

            retire_future = False
            with self._early_recv_lock:
                self._early_recv_reserved.discard(key)
                if (
                    fields.connection in self._early_recv_failed_connections
                    or fields.connection in self._early_recv_dropping
                    or self._early_recv_discarded.get(key)
                    == self._lwd_op_owner_epochs.get(key, 0)
                ):
                    self._early_recv_retiring[key] = future
                    if self._early_recv_discarded.get(key) == self._lwd_op_owner_epochs.get(key, 0):
                        self._early_recv_retire_seqnos.add(key)
                    retire_future = True
                else:
                    self._early_recv_futures[key] = future
                    inflight = len(self._early_recv_futures)
                    queued = len(self._early_recv_pending)
                if self._early_recv_current_key == key:
                    self._early_recv_current_key = None
            if retire_future:
                # The drop raced the lock-free submit. Its future belongs to
                # the old session and must drain, never re-enter the ledger.
                blocked.add(fields.connection)
                continue
            lwd_logger.info(
                "[Lwd][pre-recv] SUBMIT connection=%s channel=%s seqno=%d "
                "num_tokens=%d aux_rows=%d inflight=%d queued=%d",
                fields.connection,
                key[1].value,
                fields.seqno,
                fields.num_tokens,
                fields.aux_rows,
                inflight,
                queued,
            )
            if lwd_observability.enabled:
                lwd_observability.heartbeat(
                    "pre_recv",
                    progress=True,
                    state=f"SUBMIT connection={fields.connection} seqno={fields.seqno}",
                )

    def _report_irecv_completions(self) -> None:
        """Publish each connection's contiguous completion prefix independently.

        Publishing a finished receive frees its slot immediately. A report
        group is committed only when the shared bounded queue can hold the
        whole group; overflow fails the connection owning the backlog rather
        than stopping unrelated connections from harvesting. Every enqueue is
        a non-blocking ``timeout=0`` probe, so the comm thread never re-parks
        on the GIL — the exact condition that starved hint consumption and
        froze the engine at its step head.
        """
        stager = self._lwd_stager
        if stager is None:
            return
        self._early_recv_drain_retiring()
        with self._early_recv_lock:
            pending = [
                (
                    key,
                    future,
                    self._lwd_op_owner_epochs.get(
                        key, self._lwd_owner_epochs.get(key[0], 0)
                    ),
                )
                for key, future in sorted(
                    self._early_recv_futures.items(),
                    key=lambda item: (item[0][0], item[0][2]),
                )
            ]
        blocked: set[ConnectionId] = set()
        for key, future, owner_epoch in pending:
            connection, channel, seqno = key
            if (
                connection in blocked
                or connection in self._early_recv_failed_connections
                or connection in self._early_recv_dropping
            ):
                continue
            done_mq = self._irecv_done_mqs.get(connection)
            self._early_recv_current_key = key
            try:
                if done_mq is None:
                    # No report reader for this connection: leave the future
                    # queued (aligned with the memc baseline; no consume-point
                    # fallback recycling).
                    blocked.add(connection)
                    continue
                if not future.done():
                    blocked.add(connection)
                    continue
                future.result()
                if not future.staged_done():
                    blocked.add(connection)
                    continue
                future.result()
                stage_key = (connection, seqno)
                published = stager.publish_received(stage_key)
                stager.release_if_drained(stage_key)
                arrived = [(req_id, offset + rows) for req_id, rows, offset in published]
                future.release_device_tensor()
                # refill_done must precede the watermark so a concurrent
                # drain opens the refill gate before the seqno completes.
                reports = [
                    (connection, seqno, (connection, "refill_done", req_id, nonce, owner_epoch))
                    for req_id, nonce in stager.take_refill_done(connection)
                ]
                reports.append((connection, seqno, (key, arrived, owner_epoch)))
                with self._early_recv_lock:
                    if self._lwd_op_owner_epochs.get(key) == owner_epoch:
                        self._lwd_op_owner_epochs.pop(key, None)
            except Exception as exc:
                self._lwd_route_early_recv_error(connection, seqno, exc, owner_epoch)
                blocked.add(connection)
                continue
            finally:
                self._early_recv_current_key = None
            backlog = self._lwd_queue_reports(reports, complete_key=key)
            if backlog is None:
                blocked.add(connection)
                continue
            # Logged at generation, not delivery: the report may still be
            # parked by a full done MQ; ``backlog`` (reports already waiting
            # when this one was harvested) is the backlog signal.
            lwd_logger.info(
                "[Lwd][pre-recv] REPORT connection=%s channel=%s seqno=%d arrivals=%s backlog=%d",
                connection,
                channel.value,
                seqno,
                arrived,
                backlog,
            )
            if lwd_observability.enabled:
                lwd_observability.heartbeat(
                    "pre_recv",
                    progress=True,
                    state=f"REPORT connection={connection} seqno={seqno}",
                )
        # One flush per pass covers the whole pending FIFO in order: last
        # pass's leftovers, this pass's reports, and any error a fail path
        # queued during the loop above.
        self._early_recv_drain_retiring()
        self._lwd_flush_pending_reports()
        self._early_recv_pump()

    def _lwd_flush_pending_reports(self) -> None:
        """Forward pending done reports with non-blocking enqueue probes.

        Each report is enqueued with ``timeout=0``: one availability check -
        write on success, immediate TimeoutError when the MQ is full. Timed-out
        reports are retained in FIFO order and retried on the next pass; the
        comm loop itself is the retry driver, so no timers or extra state are
        involved. A report is never dropped on a full MQ - losing a
        ``refill_done`` gate or a seqno watermark would stall the connection.
        Regular reports of a failed connection are dead letters (the error
        report has taken over), but error reports keep being delivered.
        """
        if not self._early_recv_report_pending:
            return
        with self._early_recv_lock:
            pending = self._early_recv_report_pending
            self._early_recv_report_pending = []
            self._early_recv_report_flushing = pending
        remaining: list[tuple[ConnectionId, int, Any]] = []
        stalled: set[ConnectionId] = set()
        try:
            for connection, seqno, payload in pending:
                is_error_report = (
                    isinstance(payload, tuple)
                    and len(payload) == 4
                    and payload[1] == "error"
                )
                if (
                    connection in self._early_recv_dropping
                    and connection not in self._early_recv_failed_connections
                ):
                    # A reset/removed session must not deliver its old terminal
                    # into the replacement session's done MQ.
                    continue
                if (
                    connection in self._early_recv_failed_connections
                    and not is_error_report
                ):
                    continue
                if connection in stalled:
                    remaining.append((connection, seqno, payload))
                    continue
                done_mq = self._irecv_done_mqs.get(connection)
                if done_mq is None:
                    remaining.append((connection, seqno, payload))
                    continue
                try:
                    # timeout=0 is a pure availability probe: acquire_write
                    # checks the slot once and raises immediately when the MQ is
                    # full (the spinloop extension, if ever enabled, would break
                    # this one-check contract with its 0.1s floor).
                    done_mq.enqueue(payload, timeout=0)
                    if is_error_report:
                        self._early_recv_terminal_io_errors.discard(connection)
                except TimeoutError:
                    # One full MQ stalls the rest of this connection's reports
                    # (FIFO), but not other connections'. Re-queue and try again
                    # after the comm thread has consumed more hints.
                    stalled.add(connection)
                    remaining.append((connection, seqno, payload))
                except Exception as exc:
                    if is_error_report:
                        # The terminal already exists; retry that exact report
                        # instead of recursively generating a deduplicated one.
                        stalled.add(connection)
                        remaining.append((connection, seqno, payload))
                        if connection not in self._early_recv_terminal_io_errors:
                            self._early_recv_terminal_io_errors.add(connection)
                            lwd_logger.exception(
                                "[Lwd][pre-recv] terminal report enqueue failed; "
                                "will retry connection=%s seqno=%d",
                                connection,
                                seqno,
                            )
                    else:
                        self._lwd_fail_early_recv_connection(connection, seqno, exc)
        finally:
            with self._early_recv_lock:
                self._early_recv_report_flushing = []
                remaining = [
                    item
                    for item in remaining
                    if (
                        item[0] not in self._early_recv_failed_connections
                        and item[0] not in self._early_recv_dropping
                    )
                    or (
                        item[0] in self._early_recv_failed_connections
                        and isinstance(item[2], tuple)
                        and len(item[2]) == 4
                        and item[2][1] == "error"
                    )
                ]
                # Older deferred reports precede reports queued concurrently
                # with the lock-free MQ writes.
                self._early_recv_report_pending = (
                    remaining + self._early_recv_report_pending
                )

    def _reap_lwd_down_sends(self) -> None:
        """Reap active and old-epoch DOWN sends without seqno key collisions."""
        completed: list[tuple[ConnectionId, int, int, LwdTransferFuture]] = []
        with self._early_recv_lock:
            for connection, futures in tuple(self._lwd_down_send_futures.items()):
                for seqno, future in tuple(futures.items()):
                    if not future.done():
                        continue
                    futures.pop(seqno, None)
                    key = (connection, LwdChannelType.DOWN, seqno)
                    epoch = self._lwd_op_owner_epochs.pop(
                    key, self._lwd_owner_epochs.get(connection, 0)
                )
                    completed.append((connection, seqno, epoch, future))
            retained = []
            for connection, seqno, epoch, future in self._lwd_down_send_retiring:
                if future.done():
                    completed.append((connection, seqno, epoch, future))
                else:
                    retained.append((connection, seqno, epoch, future))
            self._lwd_down_send_retiring = retained
        for connection, seqno, epoch, future in completed:
            try:
                future.result()
            except Exception as exc:
                if _link_error_cause(exc) is not None:
                    self._lwd_link_error_early_recv(connection, seqno, exc, epoch)
                else:
                    self._lwd_contain_down_send(connection, seqno, exc, epoch)

    def _lwd_submit_down_send(
        self, connection: ConnectionId, hidden: Any
    ) -> tuple[int, int, Exception | None]:
        """Allocate and track a DOWN send atomically with owner re-registration."""
        with self._early_recv_lock:
            seqno = self._lwd_next_down_seqno(connection)
            owner_epoch = self._lwd_owner_epochs.get(connection, 0)
            if connection not in self._lwd_early_recv_connections:
                return seqno, owner_epoch, None
            down_key = (connection, LwdChannelType.DOWN, seqno)
            self._lwd_op_owner_epochs[down_key] = owner_epoch
            try:
                future = lwd_get_data_plane().submit_send(
                    LwdTransferRequest(
                        channel=LwdChannelType.DOWN,
                        op="send",
                        num_elements=hidden.numel(),
                        dp_idx=connection.dp_idx,
                        edge_id=connection.edge_id,
                        cloud_id=connection.cloud_id,
                        tensor=hidden,
                        seqno=seqno,
                    )
                )
                self._lwd_down_send_futures.setdefault(connection, {})[seqno] = future
            except Exception as exc:
                self._lwd_op_owner_epochs.pop(down_key, None)
                return seqno, owner_epoch, exc
            return seqno, owner_epoch, None

    @torch.inference_mode()
    def sample_tokens(self, grammar_output: GrammarOutput) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        self._reap_lwd_down_sends()
        output = super().sample_tokens(grammar_output)
        # rank-replay DOWN: send the hidden packet (channel-async,
        # in-stream ordered). The executor output thread harvests each
        # connection's device meta behind its per-step ready event, keeping
        # this worker thread free to prepare and execute subsequent steps.
        payloads = self.model_runner.take_lwd_pending_down_payload()
        if payloads:
            is_driver = get_tp_group().is_first_rank
            carriers = []
            ready_events = {}
            for payload in payloads:
                connection = payload.connection
                hidden = payload.hidden
                meta_dev = payload.meta_dev
                seg_lens_host = payload.seg_lens_host
                ready_event = payload.ready_event
                req_ids = payload.req_ids
                seqno, owner_epoch, submit_error = self._lwd_submit_down_send(connection, hidden)
                if submit_error is not None:
                    if _link_error_cause(submit_error) is not None:
                        self._lwd_link_error_early_recv(connection, seqno, submit_error, owner_epoch)
                    else:
                        self._lwd_contain_down_send(connection, seqno, submit_error, owner_epoch)
                if not is_driver:
                    # Every rank advances the same seqno, but only TP0 returns
                    # C2E metadata through the executor's single output rank.
                    continue
                # The device meta and its ready event travel with the output;
                # the executor output thread owns the fenced D2H harvest.
                carrier = (meta_dev, seg_lens_host, req_ids, hidden.numel(), seqno, connection)
                carriers.append(carrier)
                ready_events[connection] = ready_event
            if is_driver and output is not None:
                target = output.get_model_runner_output() if isinstance(output, AsyncModelRunnerOutput) else output
                target.lwd_down_carriers = carriers
                # The events belong to this output generation and must be
                # consumed before the output crosses the process boundary.
                target.lwd_meta_ready_events = ready_events
        return output

    # ------------------------------------------------------------------ #
    # LWD housekeeping (control-plane glue)                               #
    # ------------------------------------------------------------------ #

    def shutdown(self) -> None:
        """Quiesce early receive before closing its data-plane FIFOs."""
        self._lwd_early_recv_stop.set()
        thread = self._lwd_early_recv_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=_LWD_SHUTDOWN_TIMEOUT_S)
            if thread.is_alive():
                lwd_logger.warning("[Lwd][pre-recv] comm thread did not stop within %.1fs", _LWD_SHUTDOWN_TIMEOUT_S)
        try:
            lwd_get_data_plane().shutdown(timeout=_LWD_SHUTDOWN_TIMEOUT_S)
            if thread is not None and thread.is_alive():
                # A blocked HCCL call may outlive this worker. The data plane is
                # permanently closed against new submissions, but its channels
                # must remain valid until the process exits and reaps the thread.
                lwd_logger.warning("[Lwd][pre-recv] skip channel destruction while comm thread is alive")
            else:
                from vllm_ascend.distributed.lwd_data_plane.lwd_channels import (
                    lwd_destroy_channels,
                )

                lwd_destroy_channels()
        finally:
            super().shutdown()

    def _lwd_cloud_flush_finished(self, finished_req_ids: list[str]) -> None:
        """Release runner bookkeeping and all host-stage request storage."""
        if get_tensor_model_parallel_rank() == 0:
            lwd_logger.info("[Lwd][cloud-worker] flush finished reqs=%s", list(finished_req_ids))
        self.model_runner.lwd_release_finished(finished_req_ids)
        if self._lwd_stager is None:
            return
        for req_id in finished_req_ids:
            seqnos = self._lwd_stager.batches_holding(req_id)
            self._lwd_stager.release_request(req_id)
            for seqno in seqnos:
                self._lwd_stager.release_if_drained(seqno)

    def _register_lwd_prompt_embeds_provider(self) -> None:
        """Wire the draft proposer's first-pass prompt-embeds provider.

        The provider resolves the request's prompt embeds from the
        runner's ``input_batch.req_prompt_embeds`` (already injected by
        ``_lwd_inject_remote_embeds`` during prefill); a missing entry
        (not scheduled / not LWD) returns None and the proposer falls
        back to the token-id path.
        """
        from vllm_ascend.worker.v1.spec_decode.llm_base_proposer import (
            AscendSpecDecodeBaseProposer,
        )

        runner = self.model_runner

        def _lwd_prompt_embeds_provider(req_id: str) -> torch.Tensor | None:
            idx = runner.input_batch.req_id_to_index.get(req_id)
            if idx is None:
                return None
            return runner.input_batch.req_prompt_embeds.get(idx)

        AscendSpecDecodeBaseProposer.set_lwd_prompt_embeds_provider(_lwd_prompt_embeds_provider)

    def _lwd_next_down_seqno(self, connection: ConnectionId) -> int:
        seqno = self._lwd_down_next_seqno.get(connection, 0)
        self._lwd_down_next_seqno[connection] = seqno + 1
        return seqno
