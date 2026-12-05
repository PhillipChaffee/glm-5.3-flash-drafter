"""Collect successive fixed-clock windows in one externally owned shard on one warm TP4 engine."""

from __future__ import annotations

import math
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from gpu.modal_workers.calibration_capture import _Family, _Run
from gpu.modal_workers.calibration_contract import (
    Json,
    capture_recipe,
    file_sha,
    put_json,
    read_json,
    require,
)
from gpu.modal_workers.calibration_engine import NativeEngine, open_engine
from gpu.modal_workers.calibration_journal import CaptureDeadlineError, check_time, turn_path
from gpu.modal_workers.calibration_receipts import publications
from gpu.modal_workers.calibration_storage import (
    StorageLimitError,
    bound_shard_writes,
    final_used_reserve,
    observed_peak_shard_bytes,
)
from gpu.modal_workers.fixed_clock_core import (
    CorePause,
    generation_deadline,
    remaining_seconds,
    settlement_deadline,
)
from gpu.modal_workers.fixed_clock_inputs import FixedClockSource, load_fixed_clock_source
from gpu.modal_workers.fixed_clock_journal import (
    FixedClockShard,
    open_fixed_clock_shard,
    read_fixed_clock_shard,
    verify_window_chain,
)
from gpu.modal_workers.native_wave_journal import journal_sha256

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["read_fixed_clock_shard", "run_fixed_clock_shard"]


@dataclass
class _Worker:
    shard: FixedClockShard
    source: FixedClockSource
    deadline: float
    commit: Callable[[], None]
    families: dict[str, _Family]
    windows: list[Json] = field(default_factory=list)
    external_ids: set[str] = field(default_factory=set)
    internal_ids: set[str] = field(default_factory=set)
    engine: NativeEngine | None = None

    @property
    def directory(self) -> Path:
        return self.shard.root / self.shard.queue.name

    def _prepare(self, run: _Run) -> None:
        for family in self.families.values():
            family.advance(self.shard, self.commit, run.deadline, run.invocation.name)
            state = family.current
            if state is None:
                continue
            if state.state == "budget_cutoff":
                # Keep accepted ancestors in the balance without offering this family another lane.
                family.current = None
            else:
                require(
                    state.state in ("pending", "held", "rejected"), "Unconfirmed family frontier."
                )

    def _has_unconfirmed_frontier(self, aborting: set[str]) -> bool:
        for family in self.families.values():
            depth = len(family.ancestors)
            if depth == len(family.turns):
                continue
            turn = family.turns[depth]
            if not turn_path(self.shard.root, self.shard.queue, turn).exists():
                continue
            state = self.shard.inspect(family.turns[: depth + 1], family.ancestors)
            if state.state == "enqueued" and turn.turn_id in aborting:
                continue
            if state.state not in ("rejected", "held", "budget_cutoff", "storage_cutoff"):
                return True
        return False

    def _collect(
        self, run: _Run, stack: ExitStack, weights: Path, assets: Path, window_end: float
    ) -> tuple[str, CorePause | None]:
        target = self.source.new_position_target
        try:
            self._prepare(run)
            if run._window(self.families, target):  # noqa: SLF001 - native rolling lane admission
                if self.engine is None:
                    run.progress("starting_engine")
                    check_time(run.deadline)
                    self.engine = stack.enter_context(open_engine(weights, assets))
                run.engine_progress = self.engine.progress
                run.progress("engine_ready")
                check_time(run.deadline)
                self.engine.begin_fixed_clock_window(run.deadline)
                run.drain(self.families, target, self.engine)
        except (CaptureDeadlineError, StorageLimitError) as exc:
            return self._settle(run, exc, settlement_deadline(time.monotonic(), window_end))
        positions = sum(f.balance().retained_positions for f in self.families.values())
        return ("family_boundary" if positions >= target else "complete"), None

    def _settle(
        self, run: _Run, exc: CaptureDeadlineError | StorageLimitError, deadline: float
    ) -> tuple[str, CorePause | None]:
        reason = "storage_limit" if isinstance(exc, StorageLimitError) else "deadline"
        if reason == "storage_limit":
            run.stop_storage(str(exc))
        if not run.outstanding:
            require(not self._has_unconfirmed_frontier(set()), "Unconfirmed submission.")
            return reason, None
        if self.engine is None:
            msg = "Outstanding requests without an engine."
            raise ValueError(msg)
        remaining_seconds(deadline)
        pending = {
            lane.internal_id: e for e, lane in run.outstanding.items() if e not in run.delivered
        }
        results = self.engine.freeze_fixed_clock_window(pending, deadline)
        returned = {r.request_id for r in results}
        require(
            len(results) == len(returned)
            and all(r.finish in ("stop", "length") for r in results)
            and returned <= set(pending.values()),
            "Unconfirmed or duplicate frozen final.",
        )
        if results:
            run.record_finals(results)
        if final_used_reserve():
            reason = "storage_limit"
            run.stop_storage("Returned final evidence used the reserved journal space.")
        try:
            run.finish_delivered(self.engine, deadline, closing_storage=reason == "storage_limit")
        except StorageLimitError as err:
            run.stop_storage(str(err))
            run.record_storage_blocked_finals()
            self.commit()
            msg = "Unconfirmed final feature bytes at the storage limit."
            raise ValueError(msg) from err
        unresolved = {i: e for i, e in pending.items() if e not in returned}
        require(set(run.outstanding) == set(unresolved.values()), "Missing original final.")
        aborting = {lane.request.turn.turn_id for lane in run.outstanding.values()}
        require(not self._has_unconfirmed_frontier(aborting), "Unconfirmed submission or final.")
        pause = self.engine.abort_frozen_window(unresolved, deadline)
        require(pause.aborted == unresolved, "Unconfirmed or duplicate pause disposition.")
        self._record_core_aborts(run, pause, reason, deadline)
        return reason, pause

    def _record_core_aborts(
        self, run: _Run, pause: CorePause, reason: str, deadline: float
    ) -> None:
        receipts = []
        for internal, external in pause.aborted.items():
            remaining_seconds(deadline)
            path = run.outstanding[external].request.path
            ack = read_json(path / "enqueued.json")
            require(
                (ack["internal_id"], ack["external_id"]) == (internal, external),
                "Wrong aborted enqueue.",
            )
            receipts.append(
                (
                    path / "cutoff.json",
                    {
                        "reason": reason,
                        "time_ns": time.time_ns(),
                        "enqueue_sha256": file_sha(path / "enqueued.json"),
                        "core_finish_reason": "abort",
                        "pause_call_id": pause.call_id,
                        "internal_id": internal,
                        "external_id": external,
                    },
                )
            )
        for destination, receipt in receipts:
            remaining_seconds(deadline)
            put_json(destination, receipt)
        self.commit()
        remaining_seconds(deadline)

    def _window(self, stack: ExitStack, weights: Path, assets: Path) -> tuple[str, bool]:
        verify_window_chain(self.shard, self.windows)
        invocation = self.directory / "invocations" / str(uuid4())
        started = time.monotonic()
        window_end = min(self.deadline, started + self.source.window_seconds)
        deadline = generation_deadline(started, window_end)
        start = {
            **self.shard.owner,
            "invocation_id": invocation.name,
            "window_number": len(self.windows),
            "previous_end_sha256": self.windows[-1]["end_sha256"] if self.windows else None,
            "prior_committed_events": publications(self.directory, self.shard.queue).all,
            "start_time_ns": time.time_ns(),
            "start_monotonic": started,
            "deadline_monotonic": window_end,
            "generation_deadline_monotonic": deadline,
            "worker_deadline_monotonic": self.deadline,
            "interrupt_after": None,
        }
        invocation.mkdir()
        put_json(invocation / "start.json", start)
        self.commit()
        run = _Run(
            self.shard,
            invocation,
            deadline,
            self.commit,
            None,
            external_ids=self.external_ids,
            internal_ids=self.internal_ids,
            fixed_clock=True,
        )
        try:
            status, pause = self._collect(run, stack, weights, assets, window_end)
            settled_at = time.monotonic()
            if pause is not None:
                require(
                    settled_at < pause.deadline <= window_end,
                    "Settlement exceeded the fixed-clock window.",
                )
            events = publications(self.directory, self.shard.queue)
            new = events.generated.get(invocation.name, [])
            end = {
                **start,
                "status": status,
                "durable_end": True,
                "end_time_ns": time.time_ns(),
                "end_monotonic": time.monotonic(),
                "settled_monotonic": settled_at,
                "accepted_events": new,
                "recovered_events": [],
                "observed_committed_events": events.all,
                "accepted_this_invocation": len(new),
                "observed_committed_turns": len(events.all),
                "observed_peak_spool_bytes": run.peak_spool_bytes,
                "observed_peak_shard_bytes": observed_peak_shard_bytes(),
                "turns_sha256": journal_sha256(self.directory / "turns"),
                "core_pause": asdict(pause) if pause is not None else None,
            }
            put_json(invocation / "end.json", end)
            self.commit()
        except Exception as exc:
            if not (invocation / "end.json").exists():
                put_json(
                    invocation / "error.json", {"type": type(exc).__name__, "detail": str(exc)}
                )
                self.commit()
            raise
        self.windows.append(
            {"invocation_id": invocation.name, "end_sha256": file_sha(invocation / "end.json")}
        )
        return status, window_end == self.deadline

    def run(self, weights: Path, assets: Path) -> Json:
        status, detail = "deadline", None
        try:
            with ExitStack() as stack:
                while time.monotonic() < self.deadline:
                    status, last_window = self._window(stack, weights, assets)
                    if status != "deadline" or last_window:
                        break
        except Exception as exc:  # noqa: BLE001 - no retry after an unconfirmed writer/engine
            status, detail = "reconcile", f"{type(exc).__name__}: {exc}"
        result = {**self.shard.owner, "status": status, "detail": detail, "windows": self.windows}
        put_json(self.directory / "end.json", result)
        self.commit()
        return {**result, "end_sha256": file_sha(self.directory / "end.json")}


def run_fixed_clock_shard(  # noqa: PLR0913 - externally owned single-shard worker
    *,
    queue_path: str,
    queue_sha256: str,
    wave_id: str,
    output_root: str,
    weights_path: str,
    assets_path: str,
    commit: Callable[[], None],
    deadline: float,
) -> Json:
    """Claim one new shard and return its terminal control receipt. A claim is never resumed.

    The caller owns the hard watchdog and exclusive mount. ``deadline`` is an absolute monotonic
    cutoff that includes startup. A shorter deadline wins over the frozen function limit. Training
    credit and native references come from independent ``read_fixed_clock_shard``.
    """
    started = time.monotonic()
    require(math.isfinite(deadline), "Expected an absolute finite monotonic deadline.")
    source = load_fixed_clock_source(queue_path, queue_sha256)
    shard = open_fixed_clock_shard(source, wave_id, output_root, assets_path)
    directory = shard.root / shard.queue.name
    try:
        directory.mkdir()
    except FileExistsError:
        return {**shard.owner, "status": "already_claimed"}
    with bound_shard_writes(directory, limit=source.byte_limit):
        put_json(directory / "owner.json", shard.owner)
        put_json(directory / "recipe.json", capture_recipe())
        for name in ("turns", "invocations"):
            (directory / name).mkdir()
        commit()
        worker = _Worker(
            shard,
            source,
            min(deadline, started + source.function_seconds),
            commit,
            {f[0].family_id: _Family(f) for f in source.queue.families},
        )
        return worker.run(Path(weights_path), Path(assets_path).resolve(strict=True))
