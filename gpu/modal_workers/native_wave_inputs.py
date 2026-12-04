"""Stage ten train shards with their original pilot evidence and remaining user inputs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

from gpu.modal_workers.calibration_contract import (
    GENERATION_RECIPE,
    MAX_CONCURRENT_FAMILIES,
    PILOT_FAMILIES,
    RELEASE,
    ROOT_SEED,
    SOURCE_REVISION,
    Json,
    Turn,
    canonical,
    capture_recipe,
    file_sha,
    put_json,
    read_json,
    require,
    sha,
)
from gpu.modal_workers.calibration_history import HistoryHoldError, Prompt, Renderer
from gpu.modal_workers.calibration_queue import release_receipt, reviewed_training_turns
from gpu.modal_workers.calibration_readback import REFERENCE_ASSETS
from gpu.modal_workers.calibration_window import FamilyBalance, next_families
from gpu.modal_workers.native_wave_imports import (
    CAPTURE_RECIPE_SHA256,
    PilotImport,
    PilotShard,
    read_verified_pilot,
    unique_native_files,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    from gpu.modal_workers.native_wave_imports import NativeFile

SHARD_TARGET = 1_000_000
TRAIN_SHARDS = tuple(f"shard-{i:02d}" for i in range(10))
UNION_SCHEMA = "batch001-offline-qualified-union-wave-inputs-v1"
_HEADER = {
    "schema": "batch001-offline-native-wave-inputs-v2",
    "dispatch_authorized": False,
    "release_sha256": RELEASE,
    "generation_recipe_sha256": GENERATION_RECIPE,
    "capture_recipe_sha256": CAPTURE_RECIPE_SHA256,
    "source_revision": SOURCE_REVISION,
    "root_seed": ROOT_SEED,
    "split": "train",
}
type FamilyState = Literal["eligible", "complete", "held", "rejected", "reconcile_origin"]


@dataclass(frozen=True)
class WaveFamily:
    """A full frozen source prefix and the first turn that can advance on this snapshot."""

    turns: list[Turn]
    balance: FamilyBalance
    state: FamilyState
    reason: str | None = None
    next_ordinal: int | None = None
    successor_prompt: Prompt | None = None

    def next_input(self) -> tuple[Turn, Prompt] | None:
        """Return the next reviewed user turn and exact prompt, if eligible."""
        if self.next_ordinal is None:
            return None
        turn = self.turns[self.next_ordinal]
        if self.successor_prompt:
            return turn, self.successor_prompt
        if turn.user_ordinal != 0 or turn.offline_opening_ids is None:
            msg = "Missing qualified successor or frozen opening prompt."
            raise ValueError(msg)
        return turn, Prompt(turn.offline_opening_ids, [], "opening")


def _prior_outcome(
    turn: Turn, pilot: PilotShard | None, tail: PilotShard | None
) -> tuple[Json, Json]:
    for segment in (tail, pilot):
        if segment and turn.turn_id in segment.outcomes:
            return segment.owner, segment.outcomes[turn.turn_id]
    return {}, {}


def _family_work(
    turns: list[Turn], pilot: PilotShard | None, renderer: Renderer, tail: PilotShard | None = None
) -> WaveFamily:
    ancestors: list[tuple[str, Json]] = []
    positions = 0
    family_id = turns[0].family_id
    if pilot is None and turns[0].admission_order < PILOT_FAMILIES:
        balance = FamilyBalance(family_id, 0, len(turns), started=False)
        return WaveFamily(turns, balance, "reconcile_origin", "Missing pilot shard.")
    for ordinal, turn in enumerate(turns):
        owner, row = _prior_outcome(turn, pilot, tail)
        state = row.get("state", "pending")
        if state == "committed":
            raw = row["ancestor"]
            ancestors.append((raw["marker_sha256"], raw))
            positions += row["retained_positions"]
            continue
        remaining = len(turns) - ordinal
        started = bool(ancestors or row.get("attempts") or state == "held")
        balance = FamilyBalance(family_id, positions, remaining, started)
        if state in ("rejected", "held"):
            balance = FamilyBalance(family_id, positions, 0, started)
            reason = row["reason"] or row["attempts"][-1]["finish_reason"]
            return WaveFamily(turns, balance, state, reason)
        require(
            not tail or turn.admission_order >= PILOT_FAMILIES, "Unsettled turn in qualified union."
        )
        if state != "pending":
            # Even a complete but unmarked tensor must be reconciled by its original owner.
            return WaveFamily(turns, balance, "reconcile_origin", state)
        try:
            prompt = renderer.prepare(
                turns[: ordinal + 1],
                ancestors,
                owner=owner,
                decision=row.get("review"),
            )
        except HistoryHoldError as err:
            balance = FamilyBalance(family_id, positions, 0, started)
            return WaveFamily(turns, balance, "held", str(err))
        return WaveFamily(
            turns,
            balance,
            "eligible",
            next_ordinal=ordinal,
            successor_prompt=prompt if ordinal else None,
        )
    return WaveFamily(turns, FamilyBalance(family_id, positions, 0, started=True), "complete")


@dataclass(frozen=True)
class WaveShard:
    """One offline-only shard in local admission order, including its unchanged pilot provenance."""

    name: str
    families: list[WaveFamily]
    pilot: PilotShard | None
    tail: PilotShard | None = None

    def pilot_segments(self) -> tuple[PilotShard, ...]:
        """Return only actual journal owners, in generation order."""
        return tuple(s for s in (self.pilot, self.tail) if s is not None)

    def next_inputs(
        self, *, in_flight: frozenset[str] = frozenset()
    ) -> Iterator[tuple[Turn, Prompt]]:
        """Plan free rolling lanes around in-flight families, subject to the 1M boundary.

        These are logical candidates. The writer must still reserve space for terminal receipts.
        """
        if any(s.storage_stop is not None for s in self.pilot_segments()):
            return
        if any(f.state == "reconcile_origin" for f in self.families):
            return
        require(
            in_flight <= {f.balance.family_id for f in self.families if f.state == "eligible"}
            and len(in_flight) <= MAX_CONCURRENT_FAMILIES,
            "Invalid in-flight wave families.",
        )
        balances = [f.balance for f in self.families]
        indexed = {f.balance.family_id: f for f in self.families}
        for family_id in next_families(
            balances, MAX_CONCURRENT_FAMILIES, SHARD_TARGET, in_flight=in_flight
        ):
            work = indexed[family_id].next_input()
            if work is None:
                msg = "Family window selected an ineligible turn."
                raise ValueError(msg)
            yield work

    def summary(self) -> Json:
        """Quantify retained and outstanding work without forecasting yield from planned turns."""
        positions = sum(f.balance.retained_positions for f in self.families)
        counts: Counter[str] = Counter()
        for segment in self.pilot_segments():
            counts.update(segment.counts)
        if self.tail is not None:
            counts["attempted_families"] = len(
                {
                    row["source_row"]
                    for segment in self.pilot_segments()
                    for row in segment.outcomes.values()
                    if any("external_id" in a for a in row["attempts"])
                }
            )
        return {
            "dispatch_authorized": False,
            "target_positions": SHARD_TARGET,
            "credited_positions": positions,
            "retained_replies": counts.get("retained_replies", 0),
            "retained_tensor_bytes": counts.get("retained_tensor_bytes", 0),
            "pilot_attempted_families": counts.get("attempted_families", 0),
            "storage_cutoff_attempts": counts.get("storage_cutoff_attempts", 0),
            "storage_blocked_attempts": counts.get("storage_blocked_attempts", 0),
            "durable_storage_stops": counts.get("durable_storage_stops", 0),
            "remaining_position_target": max(0, SHARD_TARGET - positions),
            "overshoot_positions": max(0, positions - SHARD_TARGET),
            "families": len(self.families),
            "reviewed_turns": sum(len(f.turns) for f in self.families),
            "family_states": dict(Counter(f.state for f in self.families)),
            "remaining_possible_turns": sum(f.balance.remaining_turns for f in self.families),
            "next_turn_ids": [t.turn_id for t, _ in self.next_inputs()],
        }


def _training_turns(batch: Path, receipt: Json) -> list[Turn]:
    # The source join uses globs. Don't let unmanifested training files participate.
    for pattern in ("data/train/{}.parquet", "queues/train/{}/families.parquet"):
        require(
            set(batch.glob(pattern.format("shard-??")))
            == {batch / pattern.format(s) for s in TRAIN_SHARDS},
            "Unexpected training shard paths.",
        )
    require(
        set(receipt["train_shards"]) == set(TRAIN_SHARDS)
        and receipt["dispatch_authorized"] is False,
        "Expected ten frozen train-only shards.",
    )
    turns = reviewed_training_turns(batch, pilot=False)
    require(
        len({t.turn_id for t in turns})
        == len({(t.source_row, t.user_ordinal) for t in turns})
        == len(turns),
        "Repeated logical source turn in wave.",
    )
    return turns


def _shards(
    turns: list[Turn], pilot: PilotImport, receipt: Json, tail: Mapping[str, PilotShard]
) -> Iterator[WaveShard]:
    renderer = Renderer(REFERENCE_ASSETS)
    for index, name in enumerate(TRAIN_SHARDS):
        members = [t for t in turns if t.logical_shard == index]
        origin = pilot.shards.get(name)
        families = [
            _family_work(list(group), origin, renderer, tail.get(name))
            for _, group in groupby(members, attrgetter("family_id"))
        ]
        counts = receipt["train_shards"][name]
        require(
            len(members) == counts["candidate_prefix_turns"]
            and [f.turns[0].shard_admission_order for f in families]
            == list(range(counts["candidate_families"])),
            "Incomplete wave shard or incorrect local admission order.",
        )
        yield WaveShard(name, families, origin, tail.get(name))


def _write_shard_input(output: Path, shard: WaveShard, header: Json) -> Json:
    path = output / f"wave-{shard.name}.json"
    body = asdict(shard)
    if header["schema"] != UNION_SCHEMA:
        del body["tail"]
    put_json(
        path,
        {**header, **body, "source_turn_ids": [t.turn_id for f in shard.families for t in f.turns]},
    )
    return {**shard.summary(), "file_sha256": file_sha(path)}


def _write_inputs(
    output: Path, turns: list[Turn], shards: Iterable[WaveShard], receipt: Json, evidence: Json
) -> None:
    header = {**_HEADER, "schema": UNION_SCHEMA} if "pilot_union" in evidence else _HEADER
    summaries = {}
    refs: list[NativeFile] = []
    for shard in shards:
        refs.extend(f for s in shard.pilot_segments() for f in s.native_files())
        summaries[shard.name] = _write_shard_input(output, shard, header)
    files = unique_native_files(refs, training=turns)
    positions = sum(f.record.output_len for f in files)
    require(
        sum(s["credited_positions"] for s in summaries.values()) == positions,
        "Lost or repeated credit.",
    )
    put_json(
        output / "wave-inputs.json",
        {
            **header,
            **evidence,
            "admission_family_ids": [t.family_id for t in turns if t.user_ordinal == 0],
            "generation_recipe": receipt["recipe"],
            "capture_recipe": capture_recipe(),
            "reviewed_turns": len(turns),
            "remaining_possible_turns": sum(
                s["remaining_possible_turns"] for s in summaries.values()
            ),
            "pilot_attempted_families": sum(
                s["pilot_attempted_families"] for s in summaries.values()
            ),
            "retained_replies": len(files),
            "credited_positions": positions,
            "remaining_position_target": sum(
                s["remaining_position_target"] for s in summaries.values()
            ),
            "shards": summaries,
        },
    )


def stage_wave_inputs(
    batch_root: Path,
    output_dir: Path,
    *,
    pilot_queues: Path,
    pilot_downloads: Sequence[Path],
    expected_capture_id: str,
) -> str:
    """Authenticate source and pilot evidence, publish ten inputs, and return the receipt hash.

    All paths are local. Use a new output directory for each snapshot. Keep the returned
    SHA-256 independently to authenticate a later load. This interface cannot start an engine.
    """
    batch = batch_root.resolve(strict=True)
    output = output_dir.resolve()
    sources = [
        batch,
        pilot_queues.resolve(strict=True),
        *(p.resolve(strict=True) for p in pilot_downloads),
    ]
    require(not any(output.is_relative_to(p) for p in sources), "Output overlaps a frozen input.")
    require(not output.exists(), "Use a new output directory for each wave snapshot.")
    receipt = release_receipt(batch)
    turns = _training_turns(batch, receipt)
    pilot = read_verified_pilot(
        pilot_queues,
        pilot_downloads,
        {t.turn_id: t for t in turns},
        expected_capture_id=expected_capture_id,
    )
    return publish_wave_inputs(
        batch,
        output,
        turns,
        pilot,
        receipt,
        {},
        {"pilot_capture_id": pilot.capture_id, "pilot_complete": pilot.complete},
    )


def publish_wave_inputs(  # noqa: PLR0913, PLR0917 - a verified release and its evidence
    batch: Path,
    output: Path,
    turns: list[Turn],
    pilot: PilotImport,
    receipt: Json,
    tail: Mapping[str, PilotShard],
    evidence: Json,
) -> str:
    """Publish all ten verified shard inputs together or leave no handoff."""
    admission = read_json(batch / "queues/admission/policy.json")["table_sha256"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "snapshot"
        staged.mkdir()
        _write_inputs(
            staged,
            turns,
            _shards(turns, pilot, receipt, tail),
            receipt,
            {**evidence, "admission_table_sha256": admission},
        )
        digest = file_sha(staged / "wave-inputs.json")
        staged.rename(output)
    return digest


def _pinned_json(path: Path, digest: str) -> Json:
    require(file_sha(path) == digest, f"Wave input digest differs: {path.name}")
    body = read_json(path)
    require(sha(canonical(body) + b"\n") == digest, f"Wave input changed: {path.name}")
    header = {**_HEADER, "schema": UNION_SCHEMA} if body.get("schema") == UNION_SCHEMA else _HEADER
    require(all(body.get(k) == v for k, v in header.items()), "Wrong offline wave input contract.")
    return body


def load_wave_shard(directory: Path, shard: int, *, receipt_sha256: str) -> WaveShard:
    """Load a staged shard only under the receipt hash returned by independent preparation."""
    require(type(shard) is int and 0 <= shard < len(TRAIN_SHARDS), "Not a wave training shard.")
    root = directory.resolve(strict=True)
    name = TRAIN_SHARDS[shard]
    receipt = _pinned_json(root / "wave-inputs.json", receipt_sha256)
    body = _pinned_json(root / f"wave-{name}.json", receipt["shards"][name]["file_sha256"])
    require(
        body["name"] == name and body["schema"] == receipt["schema"], "Wave shard identity differs."
    )
    families = [
        WaveFamily(
            [Turn(**t) for t in f["turns"]],
            FamilyBalance(**f["balance"]),
            f["state"],
            f["reason"],
            f["next_ordinal"],
            Prompt(**f["successor_prompt"]) if f["successor_prompt"] else None,
        )
        for f in body["families"]
    ]
    return WaveShard(
        name,
        families,
        PilotShard(**body["pilot"]) if body["pilot"] else None,
        PilotShard(**body["tail"]) if body.get("tail") else None,
    )


def main() -> None:
    """Print the immutable local handoff receipt; accept no worker or allocation settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("batch_root", "output_dir", "pilot_queues"):
        parser.add_argument(name, type=Path)
    parser.add_argument("pilot_downloads", type=Path, nargs="+")
    parser.add_argument(
        "--pilot-capture-id",
        required=True,
        help="UUID from the controller's original pilot receipt",
    )
    args = parser.parse_args()
    digest = stage_wave_inputs(
        args.batch_root,
        args.output_dir,
        pilot_queues=args.pilot_queues,
        pilot_downloads=args.pilot_downloads,
        expected_capture_id=args.pilot_capture_id,
    )
    print(canonical({"dispatch_authorized": False, "receipt_sha256": digest}).decode())  # noqa: T201


if __name__ == "__main__":
    main()
