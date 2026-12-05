"""Merge quiescent local pilot and wave origins into one independently reopened Arm A manifest."""

from __future__ import annotations

import argparse
import shutil
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from gpu.modal_workers.calibration_contract import (
    Json,
    canonical,
    capture_id,
    file_sha,
    put_json,
    read_json,
    require,
    sha,
)
from gpu.modal_workers.calibration_readback import (
    VerifiedShards,
    seal_verified_download,
    verify_sealed_download,
)
from gpu.modal_workers.native_wave_imports import (
    CAPTURE_RECIPE_SHA256,
    NativeFile,
    _invocation_receipts,
    unique_native_files,
)
from gpu.modal_workers.native_wave_inputs import SHARD_TARGET, TRAIN_SHARDS
from gpu.modal_workers.native_wave_journal import (
    WaveOrigin,
    WaveRun,
    disjoint_roots,
    journal_sha256,
    lock_root,
    open_journal,
    replay_journal,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from gpu.modal_workers.calibration_contract import Turn
    from gpu.modal_workers.native_wave_imports import PilotShard
    from gpu.modal_workers.native_wave_inputs import WaveShard


@dataclass(frozen=True)
class _Origin:
    kind: str
    root: Path
    ref: NativeFile


def _segment_files(
    kind: str, root: Path, segment: PilotShard, pilot_queues: Path
) -> Iterator[_Origin]:
    for ref in segment.native_files():
        if kind == "pilot":
            ref.resolve_connector(root, pilot_queues=pilot_queues)
        yield _Origin(kind, root, ref)


def _pilot_files(run: WaveRun, shards: list[WaveShard]) -> Iterator[_Origin]:
    paths = (p.resolve(strict=True) for p in run.pilot_roots)
    roots = {
        (capture_id(root), child.name): root for root in paths for child in root.glob("shard-??")
    }
    for shard in shards:
        kinds = ("v2", "tail") if shard.tail else ("pilot",)
        for kind, segment in zip(kinds, shard.pilot_segments(), strict=False):
            root = roots[segment.owner["capture_id"], shard.name]
            yield from _segment_files(kind, root, segment, run.pilot_queues)


def wave_native_files(root: Path, owner: Json, verified: VerifiedShards) -> Iterator[NativeFile]:
    """Bind reopened wave records to their original generator and publication receipts."""
    directory = root / owner["shard"]
    for record in verified.records:
        path = root / record.file
        intent = read_json(path.with_name("intent.json"))
        marker = path.with_name("accepted.json")
        publisher = read_json(marker)["accepted_by_invocation"]
        yield NativeFile(
            owner,
            None,
            file_sha(marker),
            tuple(intent["parent_markers"]),
            intent["source_revision"],
            intent["source_row"],
            intent["user_ordinal"],
            record,
            publisher,
            {i: _invocation_receipts(directory, i) for i in {publisher, intent["invocation_id"]}},
        )


def _collect(
    run: WaveRun, roots: Mapping[int, Path], shards: list[WaveShard]
) -> tuple[list[_Origin], dict[str, Json]]:
    origins = list(_pilot_files(run, shards))
    invocations = {
        i for s in shards for segment in s.pilot_segments() for i in segment.invocation_receipts
    }
    summaries = {}
    for s, root in sorted(roots.items()):
        source = shards[s]
        run.verify_checkpoint(source.name, root)
        opened = open_journal(run, root, source, create=False)
        journal = replay_journal(opened, source)
        require(
            invocations.isdisjoint(journal.verified.runs),
            "Duplicate invocation across wave or pilot roots.",
        )
        invocations.update(journal.verified.runs)
        origins.extend(
            _Origin("wave", root, ref)
            for ref in wave_native_files(root, opened.owner, journal.verified)
        )
        pilot = sum(f.balance.retained_positions for f in source.families)
        fresh = journal.verified.counts["fresh_positions"]
        summaries[source.name] = {
            "dispatch_authorized": False,
            "finished": journal.finished(run.target_positions),
            "pilot_positions": pilot,
            "wave_positions": fresh,
            "remaining_position_target": max(0, run.target_positions - pilot - fresh),
            "overshoot_positions": max(0, pilot + fresh - run.target_positions),
        }
    unique_native_files(
        (o.ref for o in origins), training=(t for s in shards for f in s.families for t in f.turns)
    )
    return sorted(origins, key=lambda o: o.ref.record.record_id), summaries


def _seal(
    directory: Path, origins: list[_Origin], turns: Mapping[str, Turn], *, verify_only: bool = False
) -> Json:
    records = VerifiedShards()
    lineage = []
    for origin in origins:
        ref = origin.ref
        record = ref.record
        name = Path("origins") / origin.kind / ref.owner["capture_id"] / record.file
        if not verify_only:
            dest = directory / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin.root / record.file, dest)
        records.records.append(replace(record, file=name.as_posix()))
        turn = turns[record.record_id]
        lineage.append(
            {
                "origin": origin.kind,
                "merged_file": name.as_posix(),
                "source_address": turn.address(),
                "shard_admission_order": turn.shard_admission_order,
                **asdict(ref),
            }
        )
    require(bool(records.records), "No verified training records to merge.")
    seal = verify_sealed_download if verify_only else seal_verified_download
    manifest = seal(directory, records, CAPTURE_RECIPE_SHA256)
    provenance = directory / "native-origins.json"
    lineage.sort(key=lambda item: (item["source_address"]["admission_order"], item["user_ordinal"]))
    index = {"dispatch_authorized": False, "manifest_sha256": manifest, "files": lineage}
    if verify_only:
        require(file_sha(provenance) == sha(canonical(index) + b"\n"), "Origin index differs.")
    else:
        put_json(provenance, index)
    return {
        "manifest_sha256": manifest,
        "origins_sha256": file_sha(provenance),
        "retained_replies": len(origins),
        "fresh_positions": sum(r.output_len for r in records.records),
    }


def merge_wave_capture(
    run: WaveRun, roots: Mapping[int, WaveOrigin], output_dir: Path, *, snapshot: bool = False
) -> Json:
    """Publish one trainer capture after checking final shards or an explicitly partial snapshot.

    Each integer key names the only wave root for that logical shard. The ten-shard final
    requires a whole-family stop or exhausted frozen queue on every shard. Shortfalls are
    reported even when all available work finished.
    """
    require(
        bool(roots) and all(type(i) is int and 0 <= i < len(TRAIN_SHARDS) for i in roots),
        "Invalid wave shard list.",
    )
    require(snapshot or len(roots) == len(TRAIN_SHARDS), "Final merge requires all ten wave roots.")
    output = output_dir.resolve()
    run.protect_sources(output)
    require(not output.exists(), "Merge output must be a new directory.")
    resolved = {s: origin.root.resolve(strict=True) for s, origin in roots.items()}
    inspected: list[Path] = [output]
    for root in resolved.values():
        run.protect_sources(root)
        require(
            all(disjoint_roots(root, other) for other in inspected),
            "Overlapping or repeated wave roots.",
        )
        inspected.append(root)
    shards = run.authenticate()
    with ExitStack() as locks:
        for root in sorted(resolved.values()):
            locks.enter_context(lock_root(root, write=False))
        for s, root in resolved.items():
            require(
                journal_sha256(root) == roots[s].journal_sha256,
                "Wave origin journal digest differs.",
            )
        origins, summaries = _collect(run, resolved, shards)
        finished = len(roots) == len(TRAIN_SHARDS) and all(
            s["finished"] for s in summaries.values()
        )
        require(snapshot or finished, "Unfinished wave shard; final manifest withheld.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / "capture"
            stage.mkdir()
            turns = {t.turn_id: t for s in shards for f in s.families for t in f.turns}
            receipt = {
                **run.identity(),
                **_seal(stage, origins, turns),
                "shards": summaries,
                "journal_sha256": {
                    TRAIN_SHARDS[i]: origin.journal_sha256 for i, origin in roots.items()
                },
                "all_shards_finished": finished,
                "publication": "snapshot" if snapshot else "final",
            }
            put_json(stage / "merge-receipt.json", receipt)
            stage.rename(output)
    return receipt


def main() -> None:
    """Merge local, independently pinned origins. This command never opens an engine."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("receipt_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot-queues", type=Path, required=True)
    parser.add_argument("--pilot-root", action="append", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--wave-id", required=True)
    parser.add_argument("--shard-bytes", type=int, required=True)
    parser.add_argument("--target", type=int, default=SHARD_TARGET)
    parser.add_argument(
        "--origin",
        action="append",
        nargs=3,
        metavar=("SHARD", "ROOT", "JOURNAL_SHA256"),
        required=True,
    )
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    run = WaveRun(
        inputs=args.inputs,
        receipt_sha256=args.receipt_sha256,
        pilot_queues=args.pilot_queues,
        pilot_roots=tuple(args.pilot_root),
        registry=args.registry,
        wave_id=args.wave_id,
        shard_byte_limit=args.shard_bytes,
        target_positions=args.target,
    )
    origins = {int(i): WaveOrigin(Path(root), digest) for i, root, digest in args.origin}
    require(len(origins) == len(args.origin), "Repeated logical shard in merge command.")
    receipt = merge_wave_capture(run, origins, args.output, snapshot=args.snapshot)
    print(  # noqa: T201 - local CLI receipt
        canonical(
            {
                "dispatch_authorized": False,
                "manifest_sha256": receipt["manifest_sha256"],
                "fresh_positions": receipt["fresh_positions"],
                "publication": receipt["publication"],
            }
        ).decode()
    )


if __name__ == "__main__":
    main()
