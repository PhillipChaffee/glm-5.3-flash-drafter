"""Settle a single vLLM 0.34 synchronous MP client's ordered outputs at a clock boundary."""

from __future__ import annotations

import time
from concurrent.futures import Future
from dataclasses import dataclass
from importlib import import_module
from queue import Queue
from typing import Any
from uuid import uuid4

from gpu.modal_workers.calibration_contract import require
from gpu.modal_workers.calibration_journal import check_time

_MAX_SETTLEMENT_SECONDS = 60
PROTOCOL = "sync-mp-keep-then-abort-fifo-v1"


def generation_deadline(start: float, window_end: float) -> float:
    """Reserve up to one minute inside the window for pause, final evidence and connector copies."""
    return window_end - min(_MAX_SETTLEMENT_SECONDS, max(0.0, window_end - start) / 2)


def settlement_deadline(start: float, window_end: float) -> float:
    """Cap the whole control exchange even when storage stops a window early."""
    return min(window_end, start + _MAX_SETTLEMENT_SECONDS)


def remaining_seconds(deadline: float) -> float:
    """A late control operation is unconfirmed; it is never another generation cutoff."""
    left = deadline - time.monotonic()
    if left <= 0:
        msg = "Fixed-clock settlement deadline expired."
        raise TimeoutError(msg)
    return left


@dataclass(frozen=True)
class CorePause:
    """The ordered pause acknowledgement and actual ABORT terminal IDs received from its core."""

    call_id: str
    acknowledged_at: float
    aborted: dict[str, str]
    freeze_call_id: str
    frozen_at: float
    started_at: float
    deadline: float


class FixedClockCore:
    """One caller owns the SyncMPClient input socket and consumes its request-output FIFO."""

    def __init__(self, frontend: Any) -> None:  # noqa: ANN401 - pinned GPU-only vLLM
        """Refuse in-process or multi-core clients: they do not implement this output barrier."""
        self.frontend = frontend
        self.client = client = frontend.engine_core
        require(import_module("vllm").__version__ == "0.34.0", "Unknown vLLM cutoff protocol.")
        module = import_module("vllm.v1.engine.core_client")
        require(
            type(client) is module.SyncMPClient
            and not client.is_dp
            and client.engine_ranks_managed == [0]
            and frontend.dp_group is None
            and not frontend.should_execute_dummy_batch
            and type(client.outputs_queue) is Queue,
            "Fixed-clock cutoff requires one synchronous MP engine core.",
        )
        self.utility_type = module.EngineCoreRequestType.UTILITY
        self.freeze_id: str | None = None
        self.frozen_at = 0.0
        self.started_at = 0.0
        self.settle_by = 0.0
        self.call_ids: set[int] = set()

    def _utility(self, method: str, args: tuple[object, ...], deadline: float) -> str:
        # SyncMPClient.call_utility uses the same wire format but waits on Future.result forever.
        remaining_seconds(deadline)
        client = self.client
        require(not client.utility_results, "Unknown outstanding engine utility.")
        call_id = uuid4().int >> 64
        require(call_id not in self.call_ids, "Repeated engine utility call ID.")
        self.call_ids.add(call_id)
        future: Future[object] = Future()
        client.utility_results[call_id] = future
        socket = client.input_socket
        old_timeout = socket.sndtimeo
        try:
            socket.sndtimeo = 0
            client._send_input(self.utility_type, (0, call_id, method, args))  # noqa: SLF001
        finally:
            socket.sndtimeo = old_timeout
        require(future.result(timeout=remaining_seconds(deadline)) is None, "Wrong utility result.")
        remaining_seconds(deadline)
        return str(call_id)

    def resume(self, deadline: float) -> None:
        """Resume only after the preceding window's terminal receipts have been checked."""
        if self.freeze_id is not None:
            self._utility("resume_scheduler", (), settlement_deadline(time.monotonic(), deadline))
            self.freeze_id = None

    def step(self, deadline: float) -> list[Any]:
        """Wait only until the generation cutoff, then let vLLM consume its own ready packet."""
        inbox = self.client.outputs_queue
        with inbox.not_empty:
            if not inbox.not_empty.wait_for(
                lambda: bool(inbox.queue), max(0.0, deadline - time.monotonic())
            ):
                check_time(deadline)
                msg = "Engine output wait ended before its deadline."
                raise RuntimeError(msg)
            packet = inbox.queue[0]
        check_time(deadline)
        if isinstance(packet, Exception):
            raise packet
        states = self.frontend.output_processor.request_states
        finished: set[str] = set()
        for raw in packet.outputs:
            require(
                raw.request_id in states and raw.request_id not in finished,
                "Unknown or repeated core request.",
            )
            if raw.finished:
                finished.add(raw.request_id)
        # This is the sole consumer. For this non-DP client step() takes exactly one queued packet.
        return list(self.frontend.step())

    def _check_frontend(self, expected: dict[str, str]) -> None:
        states = self.frontend.output_processor.request_states
        require(
            {i: s.external_req_id for i, s in states.items()} == expected,
            "Unconfirmed frontend or enqueue identity.",
        )

    def freeze(self, expected: dict[str, str], deadline: float) -> list[Any]:
        """Freeze scheduling without cancelling live work. Drain only pre-freeze results."""
        self._check_frontend(expected)
        require(self.freeze_id is None, "Already frozen.")
        self.started_at = time.monotonic()
        self.settle_by = deadline
        require(
            deadline <= settlement_deadline(self.started_at, deadline), "Unbounded core settlement."
        )
        self.freeze_id = self._utility("pause_scheduler", ("keep", False), deadline)
        self.frozen_at = time.monotonic()
        pending = expected.copy()
        finals = self._drain_fifo(pending, deadline, aborting=False)
        self._check_frontend(pending)
        return finals

    def abort_frozen(self, expected: dict[str, str], deadline: float) -> CorePause:
        """Only this second fence can produce clock cutoffs. Require each scheduler ABORT."""
        if self.freeze_id is None:
            msg = "Cannot abort without a confirmed frozen scheduler."
            raise ValueError(msg)
        require(deadline == self.settle_by, "Core settlement deadline changed after freeze.")
        self._check_frontend(expected)
        uid = self._utility("pause_scheduler", ("abort", False), deadline)
        paused_at = time.monotonic()
        pending = expected.copy()
        self._drain_fifo(pending, deadline, aborting=True)
        require(not pending, "Missing terminal ABORT after the core pause.")
        self._check_frontend({})
        return CorePause(
            uid,
            paused_at,
            expected.copy(),
            self.freeze_id,
            self.frozen_at,
            self.started_at,
            self.settle_by,
        )

    def _drain_fifo(self, pending: dict[str, str], deadline: float, *, aborting: bool) -> list[Any]:
        finals: list[Any] = []
        inbox = self.client.outputs_queue
        # The one core and receiver put request packets in this FIFO before resolving the utility.
        while True:
            remaining_seconds(deadline)
            with inbox.mutex:
                if not inbox.queue:
                    break
                packet = inbox.queue[0]
            if isinstance(packet, Exception):
                raise packet
            require(
                packet.engine_index == 0 and packet.wave_complete is None, "Foreign core output."
            )
            terminals = _terminal_ids(packet, pending, aborting=aborting)
            outputs = self.frontend.step()
            actual = {out.request_id: out.outputs[0].finish_reason for out in outputs}
            require(
                len(actual) == len(outputs)
                and actual == terminals
                and all(out.finished and len(out.outputs) == 1 for out in outputs),
                "Core and frontend terminal outputs differ.",
            )
            finals.extend(out for out in outputs if actual[out.request_id] != "abort")
        return finals


def _terminal_ids(packet: Any, pending: dict[str, str], *, aborting: bool) -> dict[str, str]:  # noqa: ANN401
    terminals = {}
    abort_batch = []
    for raw in packet.outputs:
        internal = raw.request_id
        require(
            internal in pending and raw.error is None, "Unknown, duplicate or failed core output."
        )
        if raw.finish_reason is None:
            require(not aborting, "Decode output after the frozen scheduler fence.")
            continue
        finish = str(raw.finish_reason)
        require(
            finish in ({"abort"} if aborting else {"stop", "length"}),
            "Unexpected core finish reason.",
        )
        external = pending.pop(internal)
        terminals[external] = finish
        if finish == "abort":
            require(
                not raw.new_token_ids and raw.stop_reason is None and not raw.kv_transfer_params,
                "Not a scheduler pause ABORT output.",
            )
            abort_batch.append(internal)
    if abort_batch:
        require(
            len(abort_batch) == len(packet.outputs)
            and set(abort_batch) == set(packet.finished_requests or ()),
            "Scheduler ABORT envelope differs from its finished request IDs.",
        )
    return terminals
