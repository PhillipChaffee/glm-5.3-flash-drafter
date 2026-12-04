"""Import a quiescent pilot download without writing into its capture or changing its owners."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, TypedDict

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
from gpu.modal_workers.calibration_queue import load_queue
from gpu.modal_workers.calibration_readback import (
    VerifiedShards,
    reconcile_native_shards,
    verify_sealed_download,
)
from gpu.modal_workers.calibration_receipts import reconcile_receipts
from gpu.modal_workers.native_capture import (
    NATIVE_CAPTURE_MANIFEST,
    NativeCaptureReader,
    NativeCaptureRecord,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    from gpu.modal_workers.calibration_contract import Turn
    from gpu.modal_workers.calibration_queue import Queue

CAPTURE_RECIPE_SHA256 = sha(canonical(capture_recipe()))


class StorageStop(TypedDict):
    """The original verified storage-stop.json and its byte digest."""

    receipt: Json
    sha256: str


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
    accepted_by_invocation: str
    invocation_receipts: dict[str, dict[str, str]]

    def resolve_connector(self, origin_root: Path, *, pilot_queues: Path) -> Path:
        """Reconcile the publisher against its original pinned queue and reopen its tensor."""
        root = origin_root.resolve(strict=True)
        path = root / self.record.file
        shard = root / self.owner["shard"]
        queue = load_queue(pilot_queues.resolve(strict=True) / f"{self.owner['shard']}.json")
        require(
            shard_owner(root, queue) == read_json(shard / "owner.json") == self.owner
            and read_json(shard / "recipe.json") == capture_recipe()
            and path.parent.parent == shard / "turns" / self.record.record_id,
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
        require(
            accepted["accepted_by_invocation"] == self.accepted_by_invocation
            and accepted["file_sha256"] == self.record.file_sha256
            and accepted["turn_id"] == self.record.record_id,
            "Origin publication differs.",
        )
        siblings = ("intent.json", "enqueued.json", "final.json")
        require(
            all(file_sha(path.with_name(n)) == accepted[n] for n in siblings),
            "Changed journal at native file origin.",
        )
        source_invocation = read_json(path.with_name("intent.json"))["invocation_id"]
        _, publications = reconcile_receipts(shard, queue, self.owner)
        events = (
            publications.generated
            if source_invocation == self.accepted_by_invocation
            else publications.recovered
        )
        event = {
            "turn_id": self.record.record_id,
            "attempt": path.parent.relative_to(shard).as_posix(),
            "marker_sha256": self.accepted_sha256,
        }
        require(event in events.get(self.accepted_by_invocation, ()), "Unbound native publication.")
        require(
            set(self.invocation_receipts) == {source_invocation, self.accepted_by_invocation},
            "Missing generation or publication receipt.",
        )
        for inv, digests in self.invocation_receipts.items():
            actual = _invocation_receipts(shard, inv)
            require(actual == digests, "Changed invocation receipts at native file origin.")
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
    invocation_receipts: dict[str, dict[str, str]]
    storage_stop: StorageStop | None

    def native_files(self) -> Iterator[NativeFile]:
        """Yield only accepted records, bound to the marker and owner at the original path."""
        for row in self.outcomes.values():
            if row["state"] == "committed":
                publisher = row["accepted_by_invocation"]
                generator = row["attempts"][-1]["invocation_id"]
                yield NativeFile(
                    self.owner,
                    self.origin_manifest_sha256,
                    row["ancestor"]["marker_sha256"],
                    tuple(row["ancestor"]["parent_markers"]),
                    row["source_revision"],
                    row["source_row"],
                    row["user_ordinal"],
                    NativeCaptureRecord(**row["native_record"]),
                    publisher,
                    {i: self.invocation_receipts[i] for i in {generator, publisher}},
                )


def _json_files(directory: Path) -> dict[str, str]:
    return {p.name: file_sha(p) for p in directory.glob("*.json") if not p.name.startswith(".")}


def _invocation_receipts(shard: Path, inv: str) -> dict[str, str]:
    # Preserve missing terminal receipts on crash snapshots; do not invent an end or publisher.
    directory = shard / "invocations" / inv
    return {
        name: file_sha(directory / name)
        for name in ("start.json", "end.json", "error.json")
        if (directory / name).exists()
    }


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
        result["accepted_by_invocation"] = read_json(path / "accepted.json")[
            "accepted_by_invocation"
        ]
        result["native_logprobs"] = final["native_logprobs"]
        result["native_record"] = asdict(record)
        result["ancestor"] = {
            "marker_sha256": last["files"]["accepted.json"],
            "parent_markers": intent["parent_markers"],
            "prompt_token_ids": final["prompt_token_ids"],
            "output_token_ids": final["output_token_ids"],
        }
    return result


def import_verified_shard(
    root: Path, name: str, verified: VerifiedShards, manifest: str | None
) -> PilotShard:
    """Keep the actual journal owner and invocation evidence from a verified origin shard."""
    records = {r.record_id: r for r in verified.records}
    rows = {
        row["turn_id"]: _import_outcome(root, row, records)
        for row in verified.order
        if row["shard"] == name
    }
    shard = root / name
    storage = shard / "storage-stop.json"
    return PilotShard(
        read_json(shard / "owner.json"),
        file_sha(shard / "owner.json"),
        file_sha(root / "calibration-run.json"),
        manifest,
        verified.shards.get(name, dict(verified.counts)),
        rows,
        {
            inv: _invocation_receipts(shard, inv)
            for inv, run in verified.runs.items()
            if run["shard"] == name
        },
        {"receipt": read_json(storage), "sha256": file_sha(storage)} if storage.exists() else None,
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


def verified_pilot_queues(queues_dir: Path, training: Mapping[str, Turn]) -> list[Queue]:
    """Match both pinned raw queues, including source text and order, to the frozen train prefix."""
    directory = queues_dir.resolve(strict=True)
    entries(directory, {f"{s}.json" for s in SHARD_NAMES})
    queues = [load_queue(directory / f"{s}.json") for s in SHARD_NAMES]
    pilot_turns = {t.turn_id: t for q in queues for t in q.turns}
    require(
        pilot_turns == {k: t for k, t in training.items() if t.admission_order < PILOT_FAMILIES},
        "Pilot queues differ from the first 200 families of frozen wave admission.",
    )
    return queues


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
    queues = verified_pilot_queues(queues_dir, training)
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
        manifest = None
        if (root / NATIVE_CAPTURE_MANIFEST).exists():
            manifest = verify_sealed_download(root, verified, CAPTURE_RECIPE_SHA256)
        for q in present:
            shards[q.name] = import_verified_shard(root, q.name, verified, manifest)
    return PilotImport(expected_capture_id, shards)
