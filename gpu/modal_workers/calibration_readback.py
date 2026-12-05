"""Reconcile a frozen local download: python -m ...calibration_readback QUEUES ROOT OUT."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from glm_flash_drafter.features import CANONICAL_ARMS
from gpu.modal_workers.calibration_contract import (
    PILOT_FAMILIES,
    SHARD_NAMES,
    Json,
    capture_id,
    capture_recipe,
    put_json,
    read_json,
    require,
)
from gpu.modal_workers.calibration_history import Renderer
from gpu.modal_workers.calibration_journal import entries, shard_owner, turn_path
from gpu.modal_workers.calibration_queue import Queue, load_queue
from gpu.modal_workers.calibration_receipts import reconcile_receipts
from gpu.modal_workers.calibration_state import Shard, TurnState
from gpu.modal_workers.calibration_storage import HOST_RESERVE_BYTES, MAX_SHARD_BYTES, logical_bytes
from gpu.modal_workers.native_capture import (
    NATIVE_CAPTURE_MANIFEST,
    NativeCaptureReader,
    read_native_sample,
    seal_native_capture,
)

if TYPE_CHECKING:
    from gpu.modal_workers.calibration_contract import Turn
    from gpu.modal_workers.native_capture import NativeCaptureRecord

REFERENCE_ASSETS = Path(__file__).resolve().parents[2] / "reference/glm-5.3-flash"
_DOMAINS = ("code", "math", "stem", "chat")
_COUNTS = (
    "storage_blocked_turns",
    "storage_blocked_attempts",
    "storage_cutoff_attempts",
    "durable_storage_stops",
    "attempted_families",
    "unattempted_families",
    "held_families",
    "incomplete_families",
    "unfinished_families",
    "held_turns",
    "held_ancestor_turns",
    "rejected_turns",
    "rejected_ancestor_turns",
    "retained_replies",
    "fresh_positions",
    "retained_tensor_bytes",
    "acknowledged_enqueues",
    "attempt_directories",
    "budget_cutoff_attempts",
    "intent_only_attempts",
    "final_results",
    "length_cutoffs",
    "engine_aborts",
    "engine_errors",
    "unknown_outcome_attempts",
)


def family_states(
    shard: Shard, family: list[Turn], *, cutoff_ancestor: str = "awaiting_ancestor"
) -> list[TurnState]:
    """Replay the committed prefix and classify every descendant behind its first barrier."""
    ancestors: list[tuple[str, Json]] = []
    states = []
    barrier = ""
    for depth, turn in enumerate(family):
        if barrier:
            require(
                not turn_path(shard.root, shard.queue, turn).exists(), "Unowned descendant output."
            )
            state = TurnState(turn, barrier, [])
        else:
            state = shard.inspect(family[: depth + 1], ancestors)
            if state.state == "committed":
                ancestors.append(state.ancestor())
            else:
                barrier = {
                    "held": "held_ancestor",
                    "rejected": "rejected_ancestor",
                    "storage_blocked": "awaiting_ancestor",
                    "budget_cutoff": cutoff_ancestor,
                    "storage_cutoff": cutoff_ancestor,
                }.get(state.state, "awaiting_ancestor")
        states.append(state)
    return states


@dataclass
class VerifiedShards:
    """Accepted native records, source-order attempts and counts for one verified capture root."""

    records: list[NativeCaptureRecord] = field(default_factory=list)
    order: list[Json] = field(default_factory=list)
    runs: dict[str, Json] = field(default_factory=dict)
    requests: set[tuple[str, str]] = field(default_factory=set)
    internal: set[tuple[str, str]] = field(default_factory=set)
    counts: Counter[str] = field(default_factory=Counter)
    shards: dict[str, Json] = field(default_factory=dict)
    domains: dict[str, Counter[str]] = field(
        default_factory=lambda: {
            k: Counter(
                dict.fromkeys(("retained_replies", "fresh_positions", "retained_tensor_bytes"), 0)
            )
            for k in _DOMAINS
        }
    )

    def _attempt_receipts(self, state: TurnState, shard: Shard, counts: Counter[str]) -> list[Json]:
        attempt_rows = []
        for attempt in state.attempts:
            counts["attempt_directories"] += 1
            counts[f"{attempt.state}_attempts"] += 1
            counts["unknown_outcome_attempts"] += int(attempt.state == "enqueued")
            row: Json = {"attempt": attempt.path.name, "state": attempt.state}
            if attempt.state in ("budget_cutoff", "storage_blocked", "storage_cutoff"):
                outcome = "storage.json" if attempt.state == "storage_blocked" else "cutoff.json"
                row["cutoff"] = read_json(attempt.path / outcome)
            if attempt.state not in ("empty", "orphan_partial"):
                intent = read_json(attempt.path / "intent.json")
                invocation = intent["invocation_id"]
                require(
                    self.runs[invocation]["shard"] == shard.queue.name
                    and self.runs[invocation]["status"] != "no_durable_start",
                    "Wrong invocation owner.",
                )
                row.update(invocation_id=invocation, intent_time_ns=intent["intent_time_ns"])
                if attempt.ack is not None:
                    external = invocation, attempt.ack["external_id"]
                    internal = invocation, attempt.ack["internal_id"]
                    require(
                        external not in self.requests and internal not in self.internal,
                        "Duplicate engine request in the same invocation.",
                    )
                    self.requests.add(external)
                    self.internal.add(internal)
                    counts["acknowledged_enqueues"] += 1
                    row.update(attempt.ack)
            if attempt.final:
                counts["final_results"] += 1
                counts["length_cutoffs"] += int(attempt.final["finish_reason"] == "length")
                counts["engine_aborts"] += int(attempt.final["finish_reason"] == "abort")
                counts["engine_errors"] += int(attempt.final["finish_reason"] == "error")
                row.update(
                    finish_reason=attempt.final["finish_reason"],
                    stop_reason=attempt.final["stop_reason"],
                    output_tokens=len(attempt.final["output_token_ids"]),
                    final_time_ns=attempt.final["final_time_ns"],
                )
            attempt_rows.append(row)
        return attempt_rows

    def add_turn(self, state: TurnState, shard: Shard, counts: Counter[str]) -> None:
        """Verify and account for one source turn including all prior attempts."""
        turn = state.turn
        counts[f"{state.state}_turns"] += 1
        self.order.append(
            {
                **turn.address(),
                "shard": shard.queue.name,
                "state": state.state,
                "reason": state.reason,
                "retained_positions": (
                    state.attempts[-1].record.output_len
                    if state.attempts
                    and state.state == "committed"
                    and state.attempts[-1].record is not None
                    else 0
                ),
                "attempts": self._attempt_receipts(state, shard, counts),
            }
        )
        if state.state == "committed":
            record = state.attempts[-1].record
            if record is None:
                msg = "Acceptance without a native record."
                raise ValueError(msg)
            sample = read_native_sample(shard.root, record, len(self.records))
            require(
                sample.token_ids[-1] == record.terminal_label
                and sample.loss_mask == (0,) * record.prompt_len + (1,) * record.output_len,
                "Reopened native terminal label or current reply mask differs.",
            )
            self.records.append(record)
            counts["retained_replies"] += 1
            counts["fresh_positions"] += record.output_len
            size = (shard.root / record.file).stat().st_size
            counts["retained_tensor_bytes"] += size
            self.domains[turn.domain].update(
                {
                    "retained_replies": 1,
                    "fresh_positions": record.output_len,
                    "retained_tensor_bytes": size,
                }
            )

    def add_family(self, states: list[TurnState], shard: Shard, counts: Counter[str]) -> None:
        """Count only acknowledged families and preserve zero-yield and held outcomes."""
        counts["families"] += 1
        attempted = any(a.ack is not None for s in states for a in s.attempts)
        counts["attempted_families" if attempted else "unattempted_families"] += 1
        counts["held_families"] += int(any(s.state == "held" for s in states))
        counts["rejected_families"] += int(any(s.state == "rejected" for s in states))
        counts["incomplete_families"] += int(any(s.state != "committed" for s in states))
        settled = {"committed", "rejected", "rejected_ancestor", "held", "held_ancestor"}
        counts["unfinished_families"] += int(any(s.state not in settled for s in states))
        for state in states:
            self.add_turn(state, shard, counts)

    def add_shard(self, root: Path, queue: Queue, renderer: Renderer) -> None:
        """Validate the owner's queue and replay its families against their frozen inputs."""
        owner = shard_owner(root, queue)
        directory = root / queue.name
        counts: Counter[str] = Counter(dict.fromkeys(_COUNTS, 0))
        shard = Shard(root, queue, owner, renderer)
        if directory.exists():
            entries(
                directory,
                {"owner.json", "recipe.json", "turns", "invocations", "storage-stop.json"},
            )
            require(
                read_json(directory / "owner.json") == owner
                and read_json(directory / "recipe.json") == capture_recipe(),
                "Mixed shard capture or recipe.",
            )
            entries(directory / "turns", {t.turn_id for t in queue.turns})
            invocations, _ = reconcile_receipts(directory, queue, owner)
            require(
                not self.runs.keys() & invocations.keys(), "Duplicate invocation across shards."
            )
            self.runs.update(invocations)
        for family in queue.families:
            self.add_family(family_states(shard, family), shard, counts)
        counts["downloaded_shard_bytes"] = logical_bytes(directory)
        counts["durable_storage_stops"] = int((directory / "storage-stop.json").exists())
        counts["observed_peak_shard_bytes"] = max(
            counts["downloaded_shard_bytes"],
            *(
                r.get("observed_peak_shard_bytes", 0)
                for r in self.runs.values()
                if r["shard"] == queue.name
            ),
            0,
        )
        require(
            counts["downloaded_shard_bytes"] + HOST_RESERVE_BYTES < MAX_SHARD_BYTES,
            "Downloaded shard exceeds storage limit.",
        )
        self.counts.update(counts)
        self.shards[queue.name] = dict(counts)


def seal_verified_download(root: Path, verified: VerifiedShards, recipe: str) -> str | None:
    """Create or verify the single local trainer manifest and reopen every sample through it."""
    if verified.records and not (root / NATIVE_CAPTURE_MANIFEST).exists():
        seal_native_capture(root, verified.records, capture_recipe_sha256=recipe)
    return verify_sealed_download(root, verified, recipe)


def verify_sealed_download(root: Path, verified: VerifiedShards, recipe: str) -> str | None:
    """Check an existing seal and every training sample without creating any missing evidence."""
    manifest = root / NATIVE_CAPTURE_MANIFEST
    if not verified.records:
        require(not manifest.exists(), "Unexpected native manifest on an empty capture.")
        return None
    ordered = sorted(verified.records, key=lambda r: r.record_id)
    old = read_json(manifest)
    require(
        old["records"] == [asdict(r) for r in ordered] and old["capture_recipe_sha256"] == recipe,
        "Frozen download differs from its immutable native manifest.",
    )
    reader = NativeCaptureReader(root, CANONICAL_ARMS["A"])
    try:
        for index, sample in reader.iter_split("train"):
            record = ordered[index]
            require(
                sample.record_id == record.record_id and sum(sample.loss_mask) == record.output_len,
                "Native sample order or usable positions differ.",
            )
        return reader.manifest_sha256
    finally:
        reader.close()


def reconcile_native_shards(root: Path, inputs: list[Queue]) -> VerifiedShards:
    """Independently replay the supplied disjoint, authenticated queues in a single capture root."""
    entries(root, {*(q.name for q in inputs), "calibration-run.json", NATIVE_CAPTURE_MANIFEST})
    renderer = Renderer(REFERENCE_ASSETS)
    verified = VerifiedShards()
    all_turns = [t for q in inputs for t in q.turns]
    require(
        len({q.name for q in inputs}) == len(inputs)
        and len({t.turn_id for t in all_turns})
        == len({(t.source_row, t.user_ordinal) for t in all_turns})
        == len(all_turns),
        "Duplicate source turn across queues.",
    )
    for queue in inputs:
        verified.add_shard(root, queue, renderer)
    return verified


def readback(queues_dir: Path, output_root: Path, report_dir: Path) -> Json:
    """Reconcile both queues from raw evidence, then seal the local download exactly once."""
    root = output_root.resolve(strict=True)
    queues = queues_dir.resolve(strict=True)
    report = report_dir.resolve()
    require(not report.is_relative_to(root), "Keep the report directory outside the capture.")
    report.mkdir(parents=True, exist_ok=True)
    try:
        entries(queues, {f"{n}.json" for n in SHARD_NAMES})
        inputs = [load_queue(queues / f"{n}.json") for n in SHARD_NAMES]
        verified = reconcile_native_shards(root, inputs)
        recipe = shard_owner(root, inputs[0])["capture_recipe_sha256"]
        digest = seal_verified_download(root, verified, recipe)
        order = sorted(verified.order, key=lambda r: (r["admission_order"], r["user_ordinal"]))
        put_json(report / "source-order.json", order, replace=True)
        counts = verified.counts
        complete = (
            counts["attempted_families"] == PILOT_FAMILIES and counts["unfinished_families"] == 0
        )
        result = {
            "status": "complete" if complete else "incomplete",
            "calibration_complete": complete,
            "capture_id": capture_id(root),
            "capture_recipe_sha256": recipe,
            "manifest_sha256": digest,
            "counts": dict(counts),
            "shards": verified.shards,
            "by_domain": verified.domains,
            "invocations": verified.runs,
            "discrepancies": [],
        }
    except Exception as exc:
        put_json(
            report / "report.json",
            {
                "status": "invalid",
                "calibration_complete": False,
                "discrepancies": [f"{type(exc).__name__}: {exc}"],
                "time_ns": time.time_ns(),
            },
            replace=True,
        )
        raise
    put_json(report / "report.json", result, replace=True)
    return result


def main() -> None:
    """Publish metrics and, when records exist, the download's single trainer-readable manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queues_dir", "output_root", "report_dir"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = readback(args.queues_dir, args.output_root, args.report_dir)
    print(result["status"], args.report_dir / "report.json")  # noqa: T201 - CLI result


if __name__ == "__main__":
    main()
