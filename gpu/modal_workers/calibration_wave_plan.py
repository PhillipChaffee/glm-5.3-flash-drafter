"""Plan whole families on ten frozen train shards offline. No engine or dispatch entry point."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING

from gpu.modal_workers.calibration_contract import (
    GENERATION_RECIPE,
    MAX_CONCURRENT_FAMILIES,
    RELEASE,
    ROOT_SEED,
    Json,
    file_sha,
    put_json,
    require,
)
from gpu.modal_workers.calibration_queue import release_receipt, reviewed_training_turns
from gpu.modal_workers.calibration_readback import readback
from gpu.modal_workers.calibration_window import FamilyBalance, next_families

if TYPE_CHECKING:
    from gpu.modal_workers.calibration_contract import Turn

_SHARD_TARGET = 1_000_000
_WAVE_SHARDS = 10
_UNFINISHED = {
    "storage_blocked",
    "storage_cutoff",
    "orphan_partial",
    "pending",
    "empty",
    "intent_only",
    "enqueued",
    "budget_cutoff",
    "partial",
    "recoverable",
    "awaiting_ancestor",
}


def _family(family: list[Turn], verified: dict[str, Json]) -> Json:
    opening = family[0]
    rows = []
    started = False
    for turn in family:
        evidence = verified.get(turn.turn_id)
        state, positions = "pending", 0
        if evidence is not None:
            require(
                all(evidence[k] == v for k, v in turn.address().items())
                and evidence["shard"] == f"shard-{turn.logical_shard:02d}",
                "Verified pilot address differs from frozen wave.",
            )
            state, positions = evidence["state"], evidence["retained_positions"]
            started |= bool(evidence["attempts"]) or state in ("committed", "held", "rejected")
        rows.append(
            {
                "turn_id": turn.turn_id,
                "user_ordinal": turn.user_ordinal,
                "source_message_index": turn.source_message_index,
                "generation_seed": turn.generation_seed,
                "pilot_state": state,
                "credited_positions": positions,
            }
        )
    return {
        "family_id": opening.family_id,
        "source_row": opening.source_row,
        "admission_order": opening.admission_order,
        "shard_admission_order": opening.shard_admission_order,
        "queue_order": opening.queue_order,
        "turns": rows,
        "started": started,
        "retained_positions": sum(row["credited_positions"] for row in rows),
        "remaining_turns": sum(row["pilot_state"] in _UNFINISHED for row in rows),
    }


def _shard_plan(families: list[Json], name: str) -> Json:
    balances = [
        FamilyBalance(f["family_id"], f["retained_positions"], f["remaining_turns"], f["started"])
        for f in families
    ]
    credit = sum(f.retained_positions for f in balances)
    return {
        "shard": name,
        "target_positions": _SHARD_TARGET,
        "verified_pilot_positions": credit,
        "remaining_position_target": max(0, _SHARD_TARGET - credit),
        "next_family_window": next_families(balances, MAX_CONCURRENT_FAMILIES, _SHARD_TARGET),
        "families": families,
    }


def stage_wave_plan(
    batch_root: Path,
    output_dir: Path,
    *,
    pilot_queues: Path | None = None,
    pilot_download: Path | None = None,
) -> Json:
    """Stage original addresses in admission order, crediting only reverified records."""
    require((pilot_queues is None) == (pilot_download is None), "Supply both pilot paths together.")
    batch = batch_root.resolve(strict=True)
    receipt = release_receipt(batch)
    turns = reviewed_training_turns(batch, pilot=False)
    output = output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Json] = {}
    pilot = None
    if pilot_queues is not None and pilot_download is not None:
        directory = output / "verified-pilot"
        pilot = readback(pilot_queues, pilot_download, directory)
        evidence = {
            row["turn_id"]: row
            for row in json.loads((directory / "source-order.json").read_bytes())
        }
    require(evidence.keys() <= {t.turn_id for t in turns}, "Foreign pilot credit.")
    grouped: dict[int, list[Json]] = {i: [] for i in range(_WAVE_SHARDS)}
    for _, members in groupby(turns, attrgetter("family_id")):
        family = list(members)
        grouped[family[0].logical_shard].append(_family(family, evidence))
    shards = {}
    shard_credits: Counter[str] = Counter()
    for i, families in grouped.items():
        name = f"shard-{i:02d}"
        require(
            len(families) == receipt["train_shards"][name]["candidate_families"]
            and [f["shard_admission_order"] for f in families] == list(range(len(families))),
            "Wrong wave shard count or local order.",
        )
        plan = _shard_plan(families, name)
        path = output / f"plan-{name}.json"
        put_json(path, plan)
        shards[path.name] = file_sha(path)
        shard_credits[name] = plan["verified_pilot_positions"]
    require(
        pilot is None or sum(shard_credits.values()) == pilot["counts"]["fresh_positions"],
        "Pilot credits were lost or counted twice.",
    )
    summary = {
        "mode": "offline-plan-only",
        "dispatch_authorized": False,
        "release_sha256": RELEASE,
        "generation_recipe_sha256": GENERATION_RECIPE,
        "root_seed": ROOT_SEED,
        "families": sum(map(len, grouped.values())),
        "reviewed_turns": len(turns),
        "pilot_capture_id": pilot["capture_id"] if pilot else None,
        "pilot_manifest_sha256": pilot["manifest_sha256"] if pilot else None,
        "shard_credits": shard_credits,
        "shard_plans": shards,
    }
    put_json(output / "wave-plan.json", summary)
    return summary


def main() -> None:
    """Write ten offline plan files. These files cannot be passed to the pilot worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--pilot-queues", type=Path)
    parser.add_argument("--pilot-download", type=Path)
    args = parser.parse_args()
    stage_wave_plan(
        args.batch_root,
        args.output_dir,
        pilot_queues=args.pilot_queues,
        pilot_download=args.pilot_download,
    )


if __name__ == "__main__":
    main()
