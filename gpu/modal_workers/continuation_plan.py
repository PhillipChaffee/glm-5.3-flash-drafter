"""Build a local proposal for the original two pilot queues after a verified provider disconnect."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from gpu.modal_workers.calibration_contract import (
    SHARD_NAMES,
    Json,
    canonical,
    file_sha,
    put_json,
    read_json,
    require,
    sha,
)
from gpu.modal_workers.calibration_history import Renderer
from gpu.modal_workers.calibration_queue import Queue, load_queue
from gpu.modal_workers.calibration_readback import REFERENCE_ASSETS
from gpu.modal_workers.continuation_evidence import (
    EXTERNAL,
    SOURCE_MANIFEST,
    SOURCE_PINS,
    StoppedPilot,
    pinned,
    reopen_v2,
)
from gpu.modal_workers.native_wave_imports import CAPTURE_RECIPE_SHA256, PilotShard
from gpu.modal_workers.native_wave_inputs import WaveShard, _family_work
from gpu.modal_workers.native_wave_journal import disjoint_roots

if TYPE_CHECKING:
    from gpu.modal_workers.calibration_contract import Turn

NO_RETRY = "never-reissue-acknowledged"
RETRY_ALL = "propose-one-retry-for-every-external-cutoff"
SCHEMA = "batch001-first200-disconnect-continuation-v1"
RECEIPT = "wave-inputs.json"  # Shared journal interface; the full-wave loader rejects this schema.
# Content identities of the two independently reopened V2 imports, before any cutoff projection.
ORIGIN_SHA = {
    "shard-00": "27114640344341350af563e89bff92829ba1b99b790da4b3865675a9fecc9ae7",
    "shard-01": "27fc3abb2c7e19078409a0dbcebf2e59cc16f76de37c1f3d89076a2f2374aeba",
}


def _classify(source: Path, stopped: StoppedPilot, q: Queue, turn: Turn) -> Json:
    row = stopped.imported.shards[q.name].outcomes[turn.turn_id]
    state = row["state"]
    attempt = row["attempts"][-1] if row["attempts"] else {}
    decision = state
    origin: Json = {}
    if state == "enqueued":
        path = source / "download/capture" / q.name / "turns" / turn.turn_id / attempt["attempt"]
        slot = stopped.slots[q.name]
        clean = (
            {p.name for p in path.iterdir()} == {"intent.json", "enqueued.json"}
            and len(row["attempts"]) == 1
            and attempt["invocation_id"] == slot["invocation_id"]
        )
        if clean:
            decision = EXTERNAL if stopped.task_receipt_sha256 else "external_cutoff_candidate"
            origin = {
                "source_capture_id": stopped.imported.capture_id,
                "invocation_id": attempt["invocation_id"],
                "call_id": slot["call_id"],
                "input_id": slot["input_id"],
                "attempt": path.relative_to(source / "download/capture").as_posix(),
                "intent_sha256": file_sha(path / "intent.json"),
                "ack_sha256": file_sha(path / "enqueued.json"),
                "external_id": attempt["external_id"],
                "internal_id": attempt["internal_id"],
                "enqueue_time_ns": attempt["enqueue_time_ns"],
                "new_positions": 0,
            }
        else:
            decision = "review_ambiguous_origin"
    elif state not in (
        "committed",
        "pending",
        "held",
        "rejected",
        "awaiting_ancestor",
        "rejected_ancestor",
        "held_ancestor",
    ):
        decision = "review_ambiguous_origin"
    return {
        **turn.address(),
        "source_state": state,
        "decision": decision,
        "acknowledged_attempts": sum("external_id" in a for a in row["attempts"]),
        "source_attempts": [
            {
                k: a[k]
                for k in (
                    "attempt",
                    "invocation_id",
                    "state",
                    "internal_id",
                    "external_id",
                    "files",
                )
                if k in a
            }
            for a in row["attempts"]
        ],
        "external_origin": origin,
    }


def shard_work(  # noqa: PLR0913 - source projection and renderer assets
    queue: Queue,
    pilot: PilotShard,
    dispositions: list[Json],
    policy: str,
    reviews: dict[str, Json],
    *,
    assets: Path = REFERENCE_ASSETS,
) -> WaveShard:
    """Project decisions in a separate namespace. Committed V2 records and parents stay original."""
    require(
        policy in (NO_RETRY, RETRY_ALL)
        and [r["turn_id"] for r in dispositions] == [t.turn_id for t in queue.turns],
        "Continuation changed cohort or order.",
    )
    rows = dict(pilot.outcomes)
    for d in dispositions:
        tid, decision = d["turn_id"], d["decision"]
        row = rows[tid]
        if decision in (EXTERNAL, "external_cutoff_candidate"):
            retry = policy == RETRY_ALL
            rows[tid] = {**row, "state": "pending" if retry else "held", "reason": decision}
        elif decision == "review_ambiguous_origin":
            rows[tid] = {**row, "state": "held", "reason": decision}
        if tid in reviews:
            require(
                decision == "held"
                and "review-packet.json" in row["turn_files"]
                and reviews[tid]["packet_sha256"] == row["turn_files"]["review-packet.json"]
                and reviews[tid]["decision"] == "approve",
                "Invalid continuation semantic approval.",
            )
            rows[tid] = {**row, "state": "pending", "review": reviews[tid]}
    renderer = Renderer(assets)
    view = replace(pilot, outcomes=rows)
    families = [_family_work(f, view, renderer) for f in queue.families]
    return WaveShard(queue.name, families, view)


def _write_shard(  # noqa: PLR0913, PLR0917 - one source and its offline output
    directory: Path,
    source: Path,
    stopped: StoppedPilot,
    queue: Queue,
    policy: str,
    reviews: dict[str, Json],
) -> Json:
    dispositions = [_classify(source, stopped, queue, t) for t in queue.turns]
    pilot = stopped.imported.shards[queue.name]
    require(sha(canonical(asdict(pilot))) == ORIGIN_SHA[queue.name], "Reopened V2 import differs.")
    subset = {t.turn_id: reviews[t.turn_id] for t in queue.turns if t.turn_id in reviews}
    work = shard_work(queue, pilot, dispositions, policy, subset)
    next_turns = {
        item[0].turn_id: item for f in work.families if (item := f.next_input()) is not None
    }
    allowed = list(next_turns)
    # Verify retries against the first engine request, including its rendered history.
    for row in dispositions:
        if not row["external_origin"] or policy != RETRY_ALL:
            continue
        tid = row["turn_id"]
        item = next_turns[tid]
        old = read_json(
            source / "download/capture" / row["external_origin"]["attempt"] / "intent.json"
        )
        require(
            item[1].ids == old["prompt_token_ids"]
            and item[1].parents == old["parent_markers"]
            and old["generation_seed"] == item[0].generation_seed,
            "Retry differs from original engine input.",
        )
    path = directory / (queue.name + ".json")
    put_json(
        path,
        {
            "schema": SCHEMA,
            "shard": queue.name,
            "queue_sha256": queue.sha256,
            "policy": policy,
            "source": asdict(pilot),
            "dispositions": dispositions,
            "reviews": subset,
            "next_turns": allowed,
        },
    )
    return {
        "file_sha256": file_sha(path),
        "family_count": len(queue.families),
        "next_turns": len(allowed),
        "verified_families_attempted": pilot.counts["attempted_families"],
        "retained_replies": pilot.counts["retained_replies"],
        "positions": pilot.counts["fresh_positions"],
        "states": dict(Counter(r["decision"] for r in dispositions)),
        "review_cases": [
            r["turn_id"] for r in dispositions if r["decision"] == "review_ambiguous_origin"
        ],
    }


def stage_continuation(  # noqa: PLR0913 - CLI paths and optional trusted terminal/review evidence
    source: Path,
    queues: Path,
    output: Path,
    *,
    policy: str = NO_RETRY,
    tasks: Path | None = None,
    tasks_sha256: str | None = None,
    reviews: dict[str, Json] | None = None,
) -> str:
    """Verify the local V2 snapshot and stage two unapproved, immutable worker inputs."""
    source, queues, output = (
        source.resolve(strict=True),
        queues.resolve(strict=True),
        output.resolve(),
    )
    require(
        not output.exists() and all(disjoint_roots(output, p) for p in (source, queues)),
        "Use a new disjoint plan directory.",
    )
    inputs = [load_queue(queues / (s + ".json")) for s in SHARD_NAMES]
    require(
        set(reviews or {}) <= {t.turn_id for q in inputs for t in q.turns},
        "Review outside frozen queues.",
    )
    stopped = reopen_v2(source, queues, inputs, tasks=tasks, tasks_sha256=tasks_sha256)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "proposal"
        stage.mkdir()
        shards = {
            q.name: _write_shard(stage, source, stopped, q, policy, reviews or {}) for q in inputs
        }
        if tasks is not None:
            (stage / "provider-terminal-inputs.json").write_bytes(tasks.read_bytes())
            require(
                file_sha(stage / "provider-terminal-inputs.json") == tasks_sha256,
                "Changed provider export during staging.",
            )
        receipt = {
            "schema": SCHEMA,
            "dispatch_authorized": False,
            "policy": policy,
            "source_capture_id": stopped.imported.capture_id,
            "source_volume_id": stopped.volume_id,
            "source_receipts": SOURCE_PINS,
            "source_manifest_sha256": SOURCE_MANIFEST,
            "capture_recipe_sha256": CAPTURE_RECIPE_SHA256,
            "controlled_turn": stopped.checkpoint["turn_id"],
            "controlled_marker_sha256": stopped.checkpoint["marker_sha256"],
            "controlled_tensor_sha256": stopped.checkpoint["tensor_sha256"],
            "task_returns_sha256": tasks_sha256,
            "shards": shards,
        }
        put_json(stage / RECEIPT, receipt)
        digest = file_sha(stage / RECEIPT)
        stage.rename(output)
    return digest


def load_shard_plan(
    directory: Path, digest: str, queue: Queue, *, assets: Path = REFERENCE_ASSETS
) -> tuple[Json, WaveShard]:
    """Load this worker's original members and V2 prefix under the external plan hash."""
    root = directory.resolve(strict=True)
    receipt = pinned(root / RECEIPT, digest)
    require(
        receipt["schema"] == SCHEMA
        and receipt["dispatch_authorized"] is False
        and receipt["source_receipts"] == SOURCE_PINS
        and receipt["source_manifest_sha256"] == SOURCE_MANIFEST
        and receipt["capture_recipe_sha256"] == CAPTURE_RECIPE_SHA256
        and set(receipt["shards"]) == set(SHARD_NAMES),
        "Foreign continuation plan.",
    )
    name = queue.name
    body = pinned(root / (name + ".json"), receipt["shards"][name]["file_sha256"])
    require(
        body["schema"] == SCHEMA
        and body["shard"] == name
        and body["policy"] == receipt["policy"]
        and body["queue_sha256"] == queue.sha256
        and sha(canonical(body["source"])) == ORIGIN_SHA[name],
        "Wrong continuation shard, origin or retry policy.",
    )
    _verify_dispositions(queue, body, receipt["task_returns_sha256"] is not None)
    shard = shard_work(
        queue,
        PilotShard(**body["source"]),
        body["dispositions"],
        body["policy"],
        body["reviews"],
        assets=assets,
    )
    require(
        body["next_turns"]
        == [f.turns[f.next_ordinal].turn_id for f in shard.families if f.next_ordinal is not None],
        "Unreproducible continuation window.",
    )
    return receipt, shard


def _verify_dispositions(queue: Queue, body: Json, stopped: bool) -> None:  # noqa: FBT001
    for turn, item in zip(queue.turns, body["dispositions"], strict=True):
        row = body["source"]["outcomes"][turn.turn_id]
        require(
            all(item[k] == v for k, v in turn.address().items())
            and item["source_state"] == row["state"],
            "Stage changed original turn address or source state.",
        )
        state = row["state"]
        if state == "enqueued":
            last = row["attempts"][-1]
            origin = item["external_origin"]
            require(
                len(row["attempts"]) == 1
                and set(last["files"]) == {"intent.json", "enqueued.json"}
                and origin["ack_sha256"] == last["files"]["enqueued.json"]
                and origin["intent_sha256"] == last["files"]["intent.json"]
                and all(
                    origin[k] == last[k] for k in ("invocation_id", "external_id", "internal_id")
                )
                and item["decision"] == (EXTERNAL if stopped else "external_cutoff_candidate"),
                "Invalid external interruption cohort.",
            )
        elif state in (
            "pending",
            "held",
            "rejected",
            "committed",
            "held_ancestor",
            "awaiting_ancestor",
            "rejected_ancestor",
        ):
            require(
                item["decision"] == state and not item["external_origin"], "Changed V2 disposition."
            )
        else:
            require(
                item["decision"] == "review_ambiguous_origin",
                "Unacknowledged intent requires review.",
            )


def main() -> None:
    """Write a local proposal. Planning a retry never authorizes or enqueues it."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "queues", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--policy", choices=(NO_RETRY, RETRY_ALL), default=NO_RETRY)
    parser.add_argument("--task-returns", type=Path)
    parser.add_argument("--task-returns-sha256")
    args = parser.parse_args()
    print(  # noqa: T201 - CLI prints the independently retainable plan digest
        stage_continuation(
            args.source,
            args.queues,
            args.output,
            policy=args.policy,
            tasks=args.task_returns,
            tasks_sha256=args.task_returns_sha256,
        )
    )


if __name__ == "__main__":
    main()
