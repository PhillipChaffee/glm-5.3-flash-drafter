"""Stage the fixed batch-001 calibration queues: python -m ...calibration_queue BATCH OUT."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from importlib import import_module
from itertools import groupby
from operator import attrgetter
from pathlib import Path

from gpu.modal_workers.calibration_contract import (
    FAMILIES_PER_SHARD,
    GENERATION_RECIPE,
    PILOT_TURNS,
    RELEASE,
    ROOT_SEED,
    SHARD_NAMES,
    SOURCE_REVISION,
    Json,
    Turn,
    canonical,
    check_ids,
    file_sha,
    put_json,
    read_json,
    require,
    sha,
)

# Hashes of the deterministic UTF-8 staging files, not hashes supplied by a worker.
QUEUE_SHA256 = (
    "1b55787914243907feef118d0e788d6c16fdd5bf6d032accbd6d636282c8d65b",
    "2dc98fc891a4015c3d3e75538b3731a1d480620c957a1e1bb3f310a3be5a0e21",
)
_TABLES = {
    "admissions": "queues/admission/training_order.parquet",
    "calibration": "queues/calibration/first-200.parquet",
    "users": "data/calibration/first-200.parquet",
    "reviewed": "turns.parquet",
}
_REVIEWED_ROWS = """
    SELECT u.*, c.source, c.prefix_turns, c.prompt_len, c.opener_domain,
           c.dispatch_authorized AS family_authorized
    FROM users u
    JOIN calibration c USING(family_id, source_row, split, logical_shard, queue_order, train_order)
    JOIN admissions a USING(family_id, source_row, logical_shard, queue_order, train_order,
                            admission_order, shard_admission_order)
    JOIN reviewed r USING(family_id, source_row, split, domain, user_ordinal, source_message_index,
                          user_text_sha256, recheck_after_regeneration)
"""


def release_receipt(batch: Path) -> Json:
    """Check every payload in the authenticated release and return the frozen queue receipt."""
    release = batch / "release.json"
    require(file_sha(release) == RELEASE, "Unexpected batch-001 release SHA-256.")
    payloads = read_json(release)["payloads"]
    for name, attributes in payloads.items():
        path = batch / name
        require(
            path.is_relative_to(batch)
            and attributes
            == {
                "sha256": file_sha(path),
                "bytes": path.stat().st_size,
            },
            f"Release payload differs: {name}",
        )
    receipt = read_json(batch / "queues/receipt.json")
    policy = read_json(batch / "queues/admission/policy.json")
    require(
        policy["table_sha256"] == payloads[_TABLES["admissions"]]["sha256"],
        "Wrong admission table.",
    )
    require(
        policy["checkpoints"]["200"]["planned_turns"] == PILOT_TURNS, "Wrong admission checkpoint."
    )
    require(
        receipt["root_seed"] == ROOT_SEED and receipt["source_revision"] == SOURCE_REVISION,
        "Wrong release seed or source revision.",
    )
    require(
        receipt["recipe_sha256"] == sha(canonical(receipt["recipe"])) == GENERATION_RECIPE,
        "Wrong frozen generation recipe.",
    )
    return receipt


def generation_seed(family_id: str, ordinal: int) -> int:
    """Derive the original sampling seed from the frozen batch-001 turn address."""
    key = ["opb-turn-seed-v1", ROOT_SEED, SOURCE_REVISION, GENERATION_RECIPE, family_id, ordinal]
    return int.from_bytes(hashlib.sha256(canonical(key)).digest()[:8], "big") & ((1 << 63) - 1)


def _reviewed_turn(row: Json) -> Turn:
    ordinal = row["user_ordinal"]
    opening = ordinal == 0
    require(
        row["split"] == "train"
        and row["dispatch_authorized"] is False
        and row["family_authorized"] is False,
        "Wrong split or dispatch flag.",
    )
    require(
        row["requires_accepted_predecessor"] is not opening
        and row["recheck_after_regeneration"] is not opening
        and row["parent_user_ordinal"] == (None if opening else ordinal - 1),
        "Wrong parent in source prefix.",
    )
    ids = row["offline_opening_ids"]
    if opening:
        require(
            len(ids) == row["prompt_len"] == row["offline_opening_length"]
            and row["domain"] == row["opener_domain"],
            "Wrong calibration opener.",
        )
        check_ids(ids, len(ids))
    else:
        require(ids is None and row["offline_opening_length"] is None, "Frozen successor IDs.")
    require(
        row["generation_seed"] == generation_seed(row["family_id"], ordinal),
        "Wrong per-turn generation seed.",
    )
    row["user_text_sha256"] = row["user_text_sha256"].hex()
    require(sha(row["user_content"].encode()) == row["user_text_sha256"], "Wrong user text.")
    turn = Turn(**{key: row[key] for key in Turn.__dataclass_fields__})
    require(row["logical_turn_id"] == turn.turn_id, "Wrong source turn ID.")
    return turn


def reviewed_training_turns(batch: Path, *, pilot: bool) -> list[Turn]:
    """Join the authenticated admission and review tables for the pilot or the offline wave plan."""
    tables = dict(_TABLES)
    if not pilot:
        tables.update(
            calibration="queues/train/shard-??/families.parquet",
            users="data/train/shard-??.parquet",
        )
    duckdb = import_module("duckdb")
    with duckdb.connect(
        config={
            "threads": 1,
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
        }
    ) as db:
        for view, rel in tables.items():
            db.from_parquet(str(batch / rel)).create_view(view)
        scope = " WHERE a.calibration AND a.admission_order < 200" if pilot else ""
        result = db.execute(_REVIEWED_ROWS + scope + " ORDER BY admission_order, user_ordinal")
        columns = [field[0] for field in result.description]
        rows = [dict(zip(columns, row, strict=True)) for row in result.fetchall()]
    receipt = read_json(batch / "queues/receipt.json")
    subset = receipt["calibration_subset"] if pilot else receipt["splits"]["train"]
    require(
        len(rows) == subset["candidate_prefix_turns"], "Admission and reviewed turn joins differ."
    )
    turns = []
    for order, (_, group) in enumerate(groupby(rows, key=lambda r: r["family_id"])):
        family = list(group)
        require(len(family) == family[0]["prefix_turns"], "Incomplete reviewed prefix.")
        for ordinal, row in enumerate(family):
            require(
                (row["user_ordinal"], row["admission_order"]) == (ordinal, order),
                "Repeated or missing turn in admission order.",
            )
            turns.append(_reviewed_turn(row))
    require(
        len({t.source_row for t in turns})
        == len({t.family_id for t in turns})
        == subset["candidate_families"],
        "Wrong family membership.",
    )
    return turns


def stage_queues(batch_root: Path, output_dir: Path) -> tuple[str, str]:
    """Authenticate every release payload and stage only the fixed first 200 training families."""
    batch = batch_root.resolve(strict=True)
    output = output_dir.resolve()
    receipt = release_receipt(batch)
    turns = reviewed_training_turns(batch, pilot=True)
    subset = receipt["calibration_subset"]
    require(
        Counter(t.domain for t in turns) == subset["prefix_turns_by_domain"],
        "Wrong calibration domain counts.",
    )
    output.mkdir(parents=True, exist_ok=True)
    for shard, name in enumerate(SHARD_NAMES):
        members = [t for t in turns if t.logical_shard == shard]
        require(
            len({t.family_id for t in members}) == FAMILIES_PER_SHARD,
            "Wrong number of calibration families on shard.",
        )
        body = {
            "schema": "batch001-calibration-queue-v1",
            "release_sha256": RELEASE,
            "logical_shard": shard,
            "source_revision": SOURCE_REVISION,
            "root_seed": ROOT_SEED,
            "generation_recipe": receipt["recipe"],
            "generation_recipe_sha256": GENERATION_RECIPE,
            "turns": [asdict(t) for t in members],
        }
        require(sha(canonical(body) + b"\n") == QUEUE_SHA256[shard], "Staged queue digest differs.")
        put_json(output / f"{name}.json", body)
    return QUEUE_SHA256


@dataclass(frozen=True)
class Queue:
    """An authenticated train-only queue in its original admission order."""

    name: str
    sha256: str
    families: list[list[Turn]]

    @property
    def turns(self) -> list[Turn]:
        """Return all reviewed turns including follow-ups."""
        return [turn for family in self.families for turn in family]


def load_queue(path: Path) -> Queue:
    """Accept only a named and hash-pinned calibration shard, even without the Parquet source."""
    require(path.name in {f"{name}.json" for name in SHARD_NAMES}, "Not a pilot shard.")
    shard = SHARD_NAMES.index(path.stem)
    digest = file_sha(path)
    require(digest == QUEUE_SHA256[shard], "Staged queue digest differs.")
    body = read_json(path)
    require(
        body["logical_shard"] == shard
        and body["release_sha256"] == RELEASE
        and sha(canonical(body["generation_recipe"])) == GENERATION_RECIPE,
        "Wrong queue owner or recipe.",
    )
    turns = [Turn(**row) for row in body["turns"]]
    return Queue(
        path.stem, digest, [list(group) for _, group in groupby(turns, attrgetter("family_id"))]
    )


def main() -> None:
    """Stage the two deterministic JSON inputs without dispatching a worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    stage_queues(args.batch_root, args.output_dir)


if __name__ == "__main__":
    main()
