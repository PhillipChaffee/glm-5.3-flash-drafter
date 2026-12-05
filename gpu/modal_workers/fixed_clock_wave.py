"""Collect successive fixed-clock windows in one externally owned shard on one warm TP4 engine."""

from __future__ import annotations

import math
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from gpu.modal_workers.calibration_capture import _Family, _Run
from gpu.modal_workers.calibration_contract import Json, capture_recipe, file_sha, put_json, require
from gpu.modal_workers.calibration_engine import NativeEngine, open_engine
from gpu.modal_workers.calibration_journal import CaptureDeadlineError, check_time, turn_path
from gpu.modal_workers.calibration_receipts import publications
from gpu.modal_workers.calibration_storage import (
    StorageLimitError,
    bound_shard_writes,
    observed_peak_shard_bytes,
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

    def _has_unconfirmed_frontier(self) -> bool:
        for family in self.families.values():
            depth = len(family.ancestors)
            if depth == len(family.turns):
                continue
            turn = family.turns[depth]
            if not turn_path(self.shard.root, self.shard.queue, turn).exists():
                continue
            state = self.shard.inspect(family.turns[: depth + 1], family.ancestors)
            if state.state not in ("rejected", "held", "budget_cutoff", "storage_cutoff"):
                return True
        return False

    def _collect(self, run: _Run, stack: ExitStack, weights: Path, assets: Path) -> str:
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
                self._drain(run, self.engine)
        except (CaptureDeadlineError, StorageLimitError) as exc:
            # Only a collector clock or byte bound can close live lanes. A transport timeout cannot.
            run._cutoffs(exc)  # noqa: SLF001 - native enqueue-bound cutoff receipts
            return "deadline" if isinstance(exc, CaptureDeadlineError) else "storage_limit"
        positions = sum(f.balance().retained_positions for f in self.families.values())
        return "family_boundary" if positions >= target else "complete"

    def _drain(self, run: _Run, engine: NativeEngine) -> None:
        try:
            run.drain(self.families, self.source.new_position_target, engine)
        except (CaptureDeadlineError, StorageLimitError):
            live = [
                lane.internal_id
                for lane in run.outstanding.values()
                if not (lane.request.path / "final.json").exists()
            ]
            engine.abort_live(live)
            raise
        except BaseException:
            engine.abort([lane.internal_id for lane in run.outstanding.values()])
            raise

    def _window(self, stack: ExitStack, weights: Path, assets: Path) -> str:
        verify_window_chain(self.shard, self.windows)
        invocation = self.directory / "invocations" / str(uuid4())
        started = time.monotonic()
        deadline = min(self.deadline, started + self.source.window_seconds)
        start = {
            **self.shard.owner,
            "invocation_id": invocation.name,
            "window_number": len(self.windows),
            "previous_end_sha256": self.windows[-1]["end_sha256"] if self.windows else None,
            "prior_committed_events": publications(self.directory, self.shard.queue).all,
            "start_time_ns": time.time_ns(),
            "start_monotonic": started,
            "deadline_monotonic": deadline,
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
        )
        try:
            status = self._collect(run, stack, weights, assets)
            events = publications(self.directory, self.shard.queue)
            new = events.generated.get(invocation.name, [])
            end = {
                **start,
                "status": status,
                "durable_end": True,
                "end_time_ns": time.time_ns(),
                "end_monotonic": time.monotonic(),
                "accepted_events": new,
                "recovered_events": [],
                "observed_committed_events": events.all,
                "accepted_this_invocation": len(new),
                "observed_committed_turns": len(events.all),
                "observed_peak_spool_bytes": run.peak_spool_bytes,
                "observed_peak_shard_bytes": observed_peak_shard_bytes(),
                "turns_sha256": journal_sha256(self.directory / "turns"),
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
        if status in ("deadline", "storage_limit"):
            require(
                not self._has_unconfirmed_frontier(),
                "Unconfirmed submission or missing final feature bytes.",
            )
        return status

    def run(self, weights: Path, assets: Path) -> Json:
        status, detail = "deadline", None
        try:
            with ExitStack() as stack:
                while time.monotonic() < self.deadline:
                    status = self._window(stack, weights, assets)
                    if status != "deadline":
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
