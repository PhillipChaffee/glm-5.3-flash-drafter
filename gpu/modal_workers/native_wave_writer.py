"""Write one local shard with an injected engine and no job launcher."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Protocol, cast
from uuid import uuid4

from gpu.modal_workers.calibration_capture import _Run
from gpu.modal_workers.calibration_contract import Json, canonical, put_json, require, sha
from gpu.modal_workers.calibration_receipts import publications, reconcile_receipts
from gpu.modal_workers.calibration_storage import (
    StorageLimitError,
    bound_shard_writes,
    observed_peak_shard_bytes,
)
from gpu.modal_workers.native_wave_inputs import TRAIN_SHARDS
from gpu.modal_workers.native_wave_journal import (
    WaveRun,
    journal_files,
    lock_root,
    open_journal,
    replay_journal,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from gpu.modal_workers.calibration_engine import Completion, NativeEngine, Request
    from gpu.modal_workers.calibration_state import Shard
    from gpu.modal_workers.native_wave_inputs import WaveShard
    from gpu.modal_workers.native_wave_journal import WaveJournal


class WaveEngine(Protocol):
    """The collector interface supplied by a caller; it has no construction or deployment method."""

    def enqueue(self, batch: list[Request]) -> list[tuple[str, str]]:
        """Return the original internal and external request IDs."""
        ...

    def next_completions(self, deadline: float, progress: Callable[[], None]) -> list[Completion]:
        """Deliver finished engine observations and original spool paths."""
        ...

    def progress(self) -> Json:
        """Return local spool measurements."""
        ...

    def abort(self, internal: list[str]) -> None:
        """Withdraw this invocation's outstanding requests."""
        ...

    def cleanup(self, path: Path) -> None:
        """Release a retired request's private spool file."""
        ...


def _local_commit() -> None:
    """Local writes already publish their complete files; no external commit is needed."""


def _drain(
    run: _Run, journal: WaveJournal, source: WaveShard, engine: WaveEngine, target: int
) -> str:
    for family in journal.families.values():
        if family.current is not None:
            family.advance(run.shard, run.commit, run.deadline, run.invocation.name)
    run.engine_progress = engine.progress
    if not run._drain(journal.families, target, cast("NativeEngine", engine)):  # noqa: SLF001
        return "interrupted"
    positions = sum(f.balance().retained_positions for f in journal.families.values())
    if positions >= target:
        return "family_boundary"
    return (
        "blocked"
        if any(f.current for f in journal.families.values())
        or any(f.state in ("held", "rejected") for f in source.families)
        else "complete"
    )


def _invoke(  # noqa: PLR0913 - invocation controls shared with the native collector
    shard: Shard,
    source: WaveShard,
    engine: WaveEngine,
    *,
    deadline: float,
    interrupt_after: int | None,
    commit: Callable[[], None],
) -> Json:
    directory = shard.root / source.name
    journal = replay_journal(shard, source)
    imported = sum(f.balance.retained_positions for f in source.families)
    result = {
        **shard.owner,
        "pilot_positions": imported,
        "wave_positions": journal.verified.counts["fresh_positions"],
    }
    if journal.blocked:
        return {**result, "status": "reconcile_origin", "accepted_this_invocation": 0}
    if journal.finished(shard.owner["target_positions"]):
        return {**result, "status": "finished", "accepted_this_invocation": 0}
    invocation = directory / "invocations" / str(uuid4())
    start = {
        **shard.owner,
        "invocation_id": invocation.name,
        "interrupt_after": interrupt_after,
        "start_time_ns": time.time_ns(),
        "prior_committed_events": publications(directory, shard.queue).all,
    }
    invocation.mkdir()
    put_json(invocation / "start.json", start)
    commit()
    run = _Run(shard, invocation, deadline, commit, interrupt_after)
    try:
        status = _drain(run, journal, source, engine, shard.owner["target_positions"])
    except TimeoutError:
        status = "deadline"
    except StorageLimitError as err:
        run.stop_storage(str(err))
        status = "storage_limit"
    except Exception as err:
        put_json(
            invocation / "error.json",
            {"dispatch_authorized": False, "type": type(err).__name__, "detail": str(err)},
        )
        commit()
        raise
    events = publications(directory, shard.queue)
    new = events.generated.get(invocation.name, [])
    after = replay_journal(shard, source)
    end = {
        **start,
        "durable_end": True,
        "status": status,
        "end_time_ns": time.time_ns(),
        "wave_barriers": after.barriers,
        "accepted_events": new,
        "recovered_events": events.recovered.get(invocation.name, []),
        "observed_committed_events": events.all,
        "accepted_this_invocation": len(new),
        "observed_committed_turns": len(events.all),
        "observed_peak_shard_bytes": observed_peak_shard_bytes(),
        "observed_peak_spool_bytes": run.peak_spool_bytes,
    }
    put_json(invocation / "end.json", end)
    commit()
    reconcile_receipts(directory, shard.queue, shard.owner)
    return {
        **end,
        "pilot_positions": imported,
        "wave_positions": after.verified.counts["fresh_positions"],
    }


def write_wave_shard(  # noqa: PLR0913 - one externally supplied engine, root and bounded invocation
    run: WaveRun,
    shard: int,
    root: Path,
    *,
    engine: WaveEngine,
    deadline: float,
    interrupt_after: int | None = None,
    commit: Callable[[], None] = _local_commit,
) -> Json:
    """Resume one shard using an already supplied engine and an explicit local storage cap.

    The caller supplies the engine, its lifetime and the absolute monotonic deadline. An input
    receipt identifies data only. No engine is constructed, no allocation is requested and
    no other shard is started. Unknown prior submissions require reconciliation.
    """
    require(type(shard) is int and 0 <= shard < len(TRAIN_SHARDS), "Not a training shard.")
    require(
        math.isfinite(deadline) and time.monotonic() < deadline,
        "Expected a future monotonic deadline.",
    )
    require(
        interrupt_after is None or (type(interrupt_after) is int and interrupt_after > 0),
        "Invalid interrupt count.",
    )
    run.protect_sources(root)
    source = run.authenticate()[shard]
    root = root.resolve()
    checkpoint = run.claim(source.name, root)
    with lock_root(root, write=True):
        run.verify_checkpoint(source.name, root)
        opened = open_journal(run, root, source, create=True)
        with bound_shard_writes(root / source.name, limit=run.shard_byte_limit):
            result = _invoke(
                opened,
                source,
                engine,
                deadline=deadline,
                interrupt_after=interrupt_after,
                commit=commit,
            )
        files = journal_files(root)
        digest = sha(canonical(files))
        put_json(
            checkpoint,
            {"dispatch_authorized": False, "files": files, "journal_sha256": digest},
            replace=True,
        )
        return {**result, "journal_sha256": digest}
