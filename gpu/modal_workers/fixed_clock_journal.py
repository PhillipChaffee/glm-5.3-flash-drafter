"""Reopen a fixed-clock shard from its original source, window receipts and native files."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from gpu.modal_workers.calibration_contract import (
    Json,
    capture_id,
    capture_recipe,
    file_sha,
    read_json,
    require,
)
from gpu.modal_workers.calibration_history import Renderer
from gpu.modal_workers.calibration_journal import entries, shard_owner, turn_path
from gpu.modal_workers.calibration_readback import VerifiedShards, family_states
from gpu.modal_workers.calibration_receipts import reconcile_receipts
from gpu.modal_workers.calibration_state import Shard, TurnState
from gpu.modal_workers.calibration_storage import HOST_RESERVE_BYTES, logical_bytes
from gpu.modal_workers.fixed_clock_core import PROTOCOL, generation_deadline, settlement_deadline
from gpu.modal_workers.fixed_clock_inputs import (
    PRIOR_MANIFEST,
    FixedClockSource,
    load_fixed_clock_source,
)
from gpu.modal_workers.native_capture import native_manifest_sha256
from gpu.modal_workers.native_wave_imports import CAPTURE_RECIPE_SHA256, unique_native_files
from gpu.modal_workers.native_wave_inputs import SHARD_TARGET, TRAIN_SHARDS
from gpu.modal_workers.native_wave_journal import journal_sha256
from gpu.modal_workers.native_wave_merge import wave_native_files

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpu.modal_workers.calibration_contract import Turn


@dataclass
class FixedClockShard(Shard):
    """A single-use owner: immutable source holds have no attempt or overridable review."""

    excluded: frozenset[str]

    def inspect(
        self,
        prefix: list[Turn],
        ancestors: list[tuple[str, Json]],
        commit: Callable[[], None] | None = None,
        *,
        publisher: str | None = None,
    ) -> TurnState:
        """Apply source exclusions before rendering text and never recover another submission."""
        turn = prefix[-1]
        path = turn_path(self.root, self.queue, turn)
        if turn.turn_id in self.excluded:
            require(not path.exists(), "Journal on an immutable source review hold.")
            return TurnState(turn, "held", [], reason="Immutable source review hold.")
        require(not (path / "review.json").exists(), "Unexpected change to a single-use review.")
        state = super().inspect(
            prefix, ancestors, None if path.exists() else commit, publisher=publisher
        )
        require(len(state.attempts) <= 1, "Repeated fixed-clock attempt.")
        return state


def open_fixed_clock_shard(
    source: FixedClockSource, wave_id: str, output_root: str, assets_path: str
) -> FixedClockShard:
    """Check the parent-owned UUID and source identity without writing a shard claim."""
    root = Path(output_root).resolve(strict=True)
    require(capture_id(root) == wave_id, "Wrong fixed-clock wave UUID.")
    entries(root, {"calibration-run.json", *TRAIN_SHARDS})
    owner = {
        **shard_owner(root, source.queue),
        "cutoff_protocol": PROTOCOL,
        "prior_manifest_sha256": PRIOR_MANIFEST,
        "prior_positions": source.prior_positions,
        "target_positions": SHARD_TARGET,
        "shard_byte_limit": source.byte_limit,
        "function_limit_seconds": source.function_seconds,
        "window_seconds": source.window_seconds,
    }
    return FixedClockShard(
        root, source.queue, owner, Renderer(Path(assets_path).resolve(strict=True)), source.excluded
    )


def verify_window_chain(shard: Shard, windows: list[Json]) -> dict[str, Json]:
    """Verify the ordered, closed window receipts before any rollover or independent credit."""
    directory = shard.root / shard.queue.name
    runs, publications = reconcile_receipts(directory, shard.queue, shard.owner)
    require(
        len(windows) == len(runs) and {w["invocation_id"] for w in windows} == runs.keys(),
        "Unknown or missing fixed-clock invocation.",
    )
    previous: str | None = None
    seen: list[Json] = []
    preceding: Json | None = None
    for index, window in enumerate(windows):
        uid = window["invocation_id"]
        end = runs[uid]
        require(
            end.get("durable_end") is True
            and end["window_number"] == index
            and end["previous_end_sha256"] == previous
            and end["prior_committed_events"] == sorted(seen, key=lambda e: e["attempt"])
            and not end["recovered_events"],
            "Unconfirmed or inconsistent fixed-clock window.",
        )
        _check_window_clock(end, preceding)
        previous = file_sha(directory / "invocations" / uid / "end.json")
        require(previous == window["end_sha256"], "Changed fixed-clock end receipt.")
        seen.extend(end["accepted_events"])
        preceding = end
    require(sorted(seen, key=lambda e: e["attempt"]) == publications.all, "Lost accepted prefix.")
    if windows:
        require(
            journal_sha256(directory / "turns") == end["turns_sha256"],
            "Turn journal changed after the last window.",
        )
    return runs


def _check_window_clock(end: Json, preceding: Json | None) -> None:
    started, cutoff, hard = (
        end[k] for k in ("start_monotonic", "deadline_monotonic", "worker_deadline_monotonic")
    )
    require(
        cutoff == min(hard, started + end["window_seconds"])
        and end["generation_deadline_monotonic"] == generation_deadline(started, cutoff)
        and hard <= started + end["function_limit_seconds"]
        and end["end_monotonic"] >= started
        and (
            end["status"] != "deadline"
            or end["end_monotonic"] >= end["generation_deadline_monotonic"]
        ),
        "Unconfirmed fixed-clock window duration.",
    )
    pause = end["core_pause"]
    if pause is not None:
        require(
            end["status"] in ("deadline", "storage_limit")
            and started
            <= pause["started_at"]
            <= pause["frozen_at"]
            <= pause["acknowledged_at"]
            <= end["settled_monotonic"]
            < pause["deadline"]
            <= settlement_deadline(pause["started_at"], cutoff)
            and pause["freeze_call_id"] != pause["call_id"]
            and end["settled_monotonic"] <= end["end_monotonic"]
            and (
                end["status"] != "deadline"
                or pause["frozen_at"] >= end["generation_deadline_monotonic"]
            ),
            "Core pause exceeded the fixed-clock window.",
        )
    if preceding:
        require(
            preceding["status"] == "deadline"
            and started >= preceding["end_monotonic"]
            and hard == preceding["worker_deadline_monotonic"],
            "Rollover after a terminal window or changed hard deadline.",
        )


def _reopen(shard: FixedClockShard, runs: dict[str, Json], stop: str) -> VerifiedShards:
    verified = VerifiedShards(runs=runs)
    opened = []
    for family in shard.queue.families:
        states = family_states(shard, family, cutoff_ancestor="cutoff_ancestor")
        if states[0].state != "held":
            opened.append(bool(states[0].attempts))
        if stop == "family_boundary" and states[0].attempts:
            require(
                not any(s.state == "pending" for s in states),
                "Unfinished admitted family at target.",
            )
        verified.add_family(states, shard, verified.counts)
    require(opened == sorted(opened, reverse=True), "Skipped a new family in admission order.")
    require(
        len({i for _, i in verified.requests}) == len(verified.requests)
        and len({i for _, i in verified.internal}) == len(verified.internal),
        "Repeated warm engine request ID across windows.",
    )
    return verified


def _verify_core_cutoffs(verified: VerifiedShards) -> None:
    observed: dict[str, dict[str, str]] = {i: {} for i in verified.runs}
    for row in verified.order:
        for attempt in row["attempts"]:
            if attempt["state"] not in ("budget_cutoff", "storage_cutoff"):
                continue
            uid = attempt["invocation_id"]
            end = verified.runs[uid]
            cutoff, pause = attempt["cutoff"], end["core_pause"]
            require(
                pause is not None
                and cutoff["reason"] == end["status"]
                and cutoff["pause_call_id"] == pause["call_id"]
                and cutoff["core_finish_reason"] == "abort"
                and cutoff["internal_id"] == attempt["internal_id"]
                and cutoff["external_id"] == attempt["external_id"],
                "Cutoff lacks its acknowledged enqueue and core ABORT.",
            )
            observed[uid][attempt["internal_id"]] = attempt["external_id"]
    for uid, end in verified.runs.items():
        pause = end["core_pause"]
        require(
            observed[uid] == (pause["aborted"] if pause else {}),
            "Lost or extra core ABORT receipt.",
        )


def read_fixed_clock_shard(
    queue_path: str,
    queue_sha256: str,
    wave_id: str,
    output_root: str,
    assets_path: str,
) -> Json:
    """Verify a quiescent download without writing to it. Only ``verified`` carries new credit.

    ``reconcile`` means an invocation, final or submission is unconfirmed. Contradictory
    evidence raises. Native file paths in a verified response are relative to output_root.
    """
    source = load_fixed_clock_source(queue_path, queue_sha256)
    shard = open_fixed_clock_shard(source, wave_id, output_root, assets_path)
    directory = shard.root / shard.queue.name
    incomplete = {**shard.owner, "status": "reconcile", "native_files": [], "wave_positions": 0}
    if not (directory / "invocations").is_dir():
        return {**incomplete, "detail": "Missing shard invocation journal."}
    entries(
        directory,
        {"owner.json", "recipe.json", "turns", "invocations", "storage-stop.json", "end.json"},
    )
    require(
        read_json(directory / "owner.json") == shard.owner
        and read_json(directory / "recipe.json") == capture_recipe(),
        "Wrong fixed-clock owner or recipe.",
    )
    entries(directory / "turns", {t.turn_id for t in shard.queue.turns})
    terminal = directory / "end.json"
    end = (
        read_json(terminal)
        if terminal.exists()
        else {**incomplete, "detail": "Missing terminal shard receipt."}
    )
    require(all(end[k] == v for k, v in shard.owner.items()), "Mixed terminal shard receipt.")
    if end["status"] == "reconcile":
        runs, _ = reconcile_receipts(directory, shard.queue, shard.owner)
        observed = _reopen(shard, runs, "reconcile")
        return {
            **incomplete,
            "detail": end["detail"],
            "source_order": observed.order,
            "observed_counts": dict(observed.counts),
        }
    runs = verify_window_chain(shard, end["windows"])
    verified = _reopen(shard, runs, end["status"])
    _verify_core_cutoffs(verified)
    states = Counter(row["state"] for row in verified.order)
    settled = {
        "committed",
        "pending",
        "held",
        "rejected",
        "held_ancestor",
        "rejected_ancestor",
        "budget_cutoff",
        "storage_cutoff",
        "cutoff_ancestor",
        "awaiting_ancestor",
    }
    if states.keys() - settled:
        return {**incomplete, "detail": "Unconfirmed source outcome.", "states": dict(states)}
    last = runs[end["windows"][-1]["invocation_id"]] if end["windows"] else {}
    fresh = verified.counts["fresh_positions"]
    require(
        end["status"] == last.get("status", "deadline")
        and end["status"] in ("deadline", "storage_limit", "complete", "family_boundary")
        and (end["status"] != "family_boundary" or fresh >= source.new_position_target)
        and (end["status"] != "complete" or not states["pending"]),
        "Shard stop conflicts with its source accounting.",
    )
    size = logical_bytes(directory)
    require(size + HOST_RESERVE_BYTES < source.byte_limit, "Shard exceeds its byte cap.")
    refs = unique_native_files(
        wave_native_files(shard.root, shard.owner, verified), training=shard.queue.turns
    )
    return {
        **shard.owner,
        "status": "verified",
        "stop_reason": end["status"],
        "wave_positions": fresh,
        "total_positions": source.prior_positions + fresh,
        "retained_replies": len(refs),
        "manifest_sha256": native_manifest_sha256(verified.records, CAPTURE_RECIPE_SHA256)
        if refs
        else None,
        "native_files": [asdict(ref) for ref in refs],
        "source_order": verified.order,
        "excluded_review_turn_ids": sorted(source.excluded),
        "downloaded_shard_bytes": size,
        "counts": dict(verified.counts),
        "by_domain": verified.domains,
        "windows": end["windows"],
        "end_sha256": file_sha(directory / "end.json"),
    }
