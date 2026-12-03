"""Import a quiescent pilot download without writing into its capture or changing its owners."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from glm_flash_drafter.features import CANONICAL_ARMS
from gpu.modal_workers.calibration_contract import (
    PILOT_FAMILIES,
    SHARD_NAMES,
    SOURCE_REVISION,
    Json,
    canonical,
    capture_id,
    capture_recipe,
    file_sha,
    read_json,
    require,
    sha,
)
from gpu.modal_workers.calibration_journal import entries, shard_owner, verify_tensor
from gpu.modal_workers.calibration_queue import Queue, load_queue
from gpu.modal_workers.calibration_readback import (
    VerifiedShards,
    reconcile_native_shards,
    seal_verified_download,
)
from gpu.modal_workers.native_capture import (
    NATIVE_CAPTURE_MANIFEST,
    NativeCaptureReader,
    NativeCaptureRecord,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    from gpu.modal_workers.calibration_contract import Turn

CAPTURE_RECIPE_SHA256 = sha(canonical(capture_recipe()))


@dataclass(frozen=True)
class NativeFile:
    """A verified connector path relative to its original capture, with its unchanged record ID."""

    owner: Json
    origin_manifest_sha256: str | None
    accepted_sha256: str
    parent_markers: tuple[str, ...]
    source_revision: str
    source_row: int
    user_ordinal: int
    record: NativeCaptureRecord

    def resolve_connector(self, origin_root: Path) -> Path:
        """Reopen the original acceptance, journal receipts and tensor at their verified owner."""
        root = origin_root.resolve(strict=True)
        path = root / self.record.file
        require(
            capture_id(root) == self.owner["capture_id"]
            and read_json(root / self.owner["shard"] / "owner.json") == self.owner
            and path.parent.parent == root / self.owner["shard"] / "turns" / self.record.record_id,
            "Wrong origin for a retained native file.",
        )
        if self.origin_manifest_sha256 is not None:
            reader = NativeCaptureReader(root, CANONICAL_ARMS["A"])
            try:
                require(
                    reader.manifest_sha256 == self.origin_manifest_sha256,
                    "Origin manifest changed.",
                )
            finally:
                reader.close()
        marker = path.with_name("accepted.json")
        require(file_sha(marker) == self.accepted_sha256, "Origin acceptance marker changed.")
        accepted = read_json(marker)
        siblings = ("intent.json", "enqueued.json", "final.json")
        require(
            all(file_sha(path.with_name(n)) == accepted[n] for n in siblings),
            "Changed journal at native file origin.",
        )
        verify_tensor(root, self.record)
        return path


def unique_native_files(
    files: Iterable[NativeFile], *, training: Iterable[Turn]
) -> list[NativeFile]:
    """Combine independently verified references in native manifest order; reject any replay.

    This is the join for a later single trainer manifest, not a verifier of arbitrary records.
    Neither a new capture UUID nor a different tensor hash gives a source turn a second credit.
    """
    ordered = sorted(files, key=lambda f: f.record.record_id)
    require(
        len({f.record.record_id for f in ordered})
        == len({(f.source_row, f.user_ordinal) for f in ordered})
        == len(ordered),
        "Duplicate logical turn across native files or origin roots.",
    )
    frozen = {t.turn_id: t for t in training}
    markers = {(f.source_row, f.user_ordinal): f.accepted_sha256 for f in ordered}
    for f in ordered:
        record = f.record
        turn = frozen.get(record.record_id)
        if turn is None:
            msg = "Native file outside frozen training membership."
            raise ValueError(msg)
        require(
            f.source_revision == SOURCE_REVISION
            and (f.source_row, f.user_ordinal) == (turn.source_row, turn.user_ordinal)
            and (record.family, record.domain) == (turn.family_id, turn.domain)
            and record.split == turn.split == "train"
            and f.owner["shard"] == f"shard-{turn.logical_shard:02d}"
            and f.owner["capture_recipe_sha256"] == CAPTURE_RECIPE_SHA256,
            "Foreign source, recipe, split or owner in native file references.",
        )
        require(
            f.parent_markers
            == tuple(markers.get((turn.source_row, n)) for n in range(turn.user_ordinal)),
            "Missing or different accepted parent across native origin roots.",
        )
    return ordered


@dataclass(frozen=True)
class PilotShard:
    """Independently replayed outcomes in the original pilot queue's namespace."""

    owner: Json
    owner_sha256: str
    run_file_sha256: str
    origin_manifest_sha256: str | None
    counts: Json
    outcomes: dict[str, Json]

    def native_files(self) -> Iterator[NativeFile]:
        """Yield only accepted records, bound to the marker and owner at the original path."""
        for row in self.outcomes.values():
            if row["state"] == "committed":
                yield NativeFile(
                    self.owner,
                    self.origin_manifest_sha256,
                    row["ancestor"]["marker_sha256"],
                    tuple(row["ancestor"]["parent_markers"]),
                    row["source_revision"],
                    row["source_row"],
                    row["user_ordinal"],
                    NativeCaptureRecord(**row["native_record"]),
                )


def _json_files(directory: Path) -> dict[str, str]:
    return {p.name: file_sha(p) for p in directory.glob("*.json") if not p.name.startswith(".")}


def _import_outcome(root: Path, row: Json, records: dict[str, NativeCaptureRecord]) -> Json:
    directory = root / row["shard"] / "turns" / row["turn_id"]
    result = {**row, "turn_files": _json_files(directory)}
    result["attempts"] = [
        {**a, "files": _json_files(directory / a["attempt"])} for a in row["attempts"]
    ]
    if "review.json" in result["turn_files"]:
        result["review"] = read_json(directory / "review.json")
    if row["state"] == "committed":
        record = records[row["turn_id"]]
        path = (root / record.file).parent
        last = result["attempts"][-1]
        require(path == directory / last["attempt"], "Accepted file and source attempt differ.")
        final, intent = read_json(path / "final.json"), read_json(path / "intent.json")
        result["native_record"] = asdict(record)
        result["ancestor"] = {
            "marker_sha256": last["files"]["accepted.json"],
            "parent_markers": intent["parent_markers"],
            "prompt_token_ids": final["prompt_token_ids"],
            "output_token_ids": final["output_token_ids"],
        }
    return result


def _import_shard(
    root: Path, queue: Queue, verified: VerifiedShards, manifest: str | None
) -> PilotShard:
    records = {r.record_id: r for r in verified.records}
    rows = {
        row["turn_id"]: _import_outcome(root, row, records)
        for row in verified.order
        if row["shard"] == queue.name
    }
    return PilotShard(
        shard_owner(root, queue),
        file_sha(root / queue.name / "owner.json"),
        file_sha(root / "calibration-run.json"),
        manifest,
        verified.shards[queue.name],
        rows,
    )


@dataclass(frozen=True)
class PilotImport:
    """A snapshot of one pilot run, optionally downloaded as disjoint shard roots."""

    capture_id: str
    shards: dict[str, PilotShard]

    @property
    def complete(self) -> bool:
        """Use acknowledged families and settled branches, not the number of files present."""
        counts = [s.counts for s in self.shards.values()]
        return sum(c["attempted_families"] for c in counts) == PILOT_FAMILIES and not any(
            c["unfinished_families"] for c in counts
        )


def read_verified_pilot(
    queues_dir: Path,
    downloads: Sequence[Path],
    training: Mapping[str, Turn],
    *,
    expected_capture_id: str,
) -> PilotImport:
    """Replay pinned queues, history and tensors; never repair or seal the original downloads.

    A missing shard has no imported credit. Multiple roots must be disjoint pieces of the
    same pilot run. Supply only one quiescent snapshot per owner, never a sequence of updates.
    """
    require(bool(downloads), "Supply at least one quiescent pilot download.")
    directory = queues_dir.resolve(strict=True)
    entries(directory, {f"{s}.json" for s in SHARD_NAMES})
    queues = [load_queue(directory / f"{s}.json") for s in SHARD_NAMES]
    pilot_turns = {t.turn_id: t for q in queues for t in q.turns}
    require(
        pilot_turns == {k: t for k, t in training.items() if t.admission_order < PILOT_FAMILIES},
        "Pilot queues differ from the first 200 families of frozen wave admission.",
    )
    roots = [p.resolve(strict=True) for p in downloads]
    runs: set[str] = set()
    shards: dict[str, PilotShard] = {}
    for root in roots:
        require(capture_id(root) == expected_capture_id, "Unexpected pilot capture UUID.")
        present = [q for q in queues if (root / q.name).exists()]
        require(not any(q.name in shards for q in present), "Duplicate pilot owner across roots.")
        verified = reconcile_native_shards(root, queues)
        require(runs.isdisjoint(verified.runs), "Duplicate pilot invocation across roots.")
        runs.update(verified.runs)
        # The existing helper validates an existing seal. Its create branch is never needed
        # here: the reconciler already reopens every accepted tensor, including on partial roots.
        manifest = None
        if (root / NATIVE_CAPTURE_MANIFEST).exists():
            manifest = seal_verified_download(root, verified, CAPTURE_RECIPE_SHA256)
        for q in present:
            shards[q.name] = _import_shard(root, q, verified, manifest)
    return PilotImport(expected_capture_id, shards)
