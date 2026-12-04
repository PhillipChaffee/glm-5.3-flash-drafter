"""Read local wave and pilot fixture outputs through the trainer loader."""

from __future__ import annotations

import json
import os
import shutil
import struct
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from test_calibration_capture import Engine, _probe_fixture
from test_native_wave_inputs import Source

from glm_flash_drafter.features import CANONICAL_ARMS
from gpu.modal_workers.calibration_contract import MAX_OUTPUT, Json, file_sha, put_json, read_json
from gpu.modal_workers.calibration_engine import Completion
from gpu.modal_workers.calibration_history import Renderer
from gpu.modal_workers.calibration_readback import REFERENCE_ASSETS
from gpu.modal_workers.native_wave_inputs import stage_wave_inputs
from gpu.modal_workers.native_wave_journal import (
    WaveOrigin,
    WaveRun,
    inspect_wave_origin,
    lock_root,
)
from gpu.modal_workers.native_wave_merge import merge_wave_capture
from gpu.modal_workers.native_wave_writer import WaveEngine, write_wave_shard
from gpu.modal_workers.stage3_runtime import WorkerRuntime, open_training_data, stream_split_samples

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture(scope="module")
def source() -> Source:
    keys = ("GLM_CALIBRATION_BATCH", "GLM_PILOT_QUEUES", "GLM_PILOT_FIXTURE")
    if not all(os.environ.get(k) for k in keys):
        pytest.skip("Set GLM_CALIBRATION_BATCH, GLM_PILOT_QUEUES and GLM_PILOT_FIXTURE.")
    pytest.importorskip("torch").set_num_threads(1)
    batch, queues, root = (Path(os.environ[k]).resolve(strict=True) for k in keys)
    return Source(batch, queues, root, read_json(root.parent / "report/report.json")["capture_id"])


@pytest.fixture(scope="module")
def handoff(source: Source, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    output = tmp_path_factory.mktemp("wave-inputs") / "verified"
    digest = source.stage(output)
    return output, digest


@pytest.fixture
def run(handoff: tuple[Path, str], source: Source, tmp_path: Path) -> WaveRun:
    output, digest = handoff
    return WaveRun(
        output,
        digest,
        source.queues,
        (source.download,),
        str(uuid4()),
        32 * 2**30,
        tmp_path / "registry",
    )


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    spool = tmp_path / "spool"
    spool.mkdir()
    return Engine(spool, Renderer(REFERENCE_ASSETS))


def write(
    run: WaveRun, index: int, root: Path, engine: WaveEngine, interrupt: int | None = None
) -> Json:
    return write_wave_shard(
        run, index, root, engine=engine, deadline=time.monotonic() + 3600, interrupt_after=interrupt
    )


def test_ten_local_origins_publish_one_trainer_capture(
    run: WaveRun, source: Source, tmp_path: Path, engine: Engine
) -> None:
    bounded = replace(run, target_positions=1)
    roots = {i: tmp_path / f"root-{i}" for i in reversed(range(10))}
    origins = {}
    for i, root in roots.items():
        result = write(bounded, i, root, engine)
        origins[i] = WaveOrigin(root, result["journal_sha256"])
        assert result["dispatch_authorized"] is False
        assert result["wave_positions"] == (0 if i < 2 else 8)
    output = tmp_path / "trainer"
    receipt = merge_wave_capture(bounded, origins, output)
    assert (
        receipt["all_shards_finished"],
        receipt["retained_replies"],
        receipt["fresh_positions"],
    ) == (True, 14, 112)
    assert receipt["dispatch_authorized"] is False
    provenance = read_json(output / "native-origins.json")
    assert provenance["manifest_sha256"] == receipt["manifest_sha256"]
    order = [
        (f["source_address"]["admission_order"], f["user_ordinal"]) for f in provenance["files"]
    ]
    assert order == sorted(order)
    for f in provenance["files"]:
        original = (
            source.download if f["origin"] == "pilot" else roots[int(f["owner"]["shard"][-2:])]
        )
        assert file_sha(output / f["merged_file"]) == file_sha(original / f["record"]["file"])
    runtime = WorkerRuntime(pytest.importorskip("torch"), None, "cpu")
    reader, _ = open_training_data(output, CANONICAL_ARMS["A"], runtime)
    try:
        seen = [(s.record_id, sum(s.loss_mask)) for _, s in stream_split_samples(reader, "train")]
    finally:
        reader.close()
    assert seen == sorted(set(seen))
    assert sum(n for _, n in seen) == 112
    with pytest.raises(ValueError, match="all ten"):
        merge_wave_capture(bounded, {2: origins[2]}, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()


def test_interruption_and_cross_root_successor_drain_at_family_boundary(
    run: WaveRun, source: Source, tmp_path: Path, engine: Engine
) -> None:
    record = next(
        r
        for r in read_json(source.download / "native-capture.json")["records"]
        if r["record_id"].endswith(":t1")
    )
    left = tmp_path / "pilot-prefix"
    source.copy_before_invocation_end(left, "shard-00", [record["family"] + ":t0"])
    inputs = tmp_path / "inputs"
    digest = stage_wave_inputs(
        source.batch,
        inputs,
        pilot_queues=source.queues,
        pilot_downloads=[left],
        expected_capture_id=source.capture_id,
    )
    bounded = replace(
        run, inputs=inputs, receipt_sha256=digest, pilot_roots=(left,), target_positions=17
    )
    root = tmp_path / "wave"
    first = write(bounded, 0, root, engine, 1)
    assert (first["status"], first["pilot_positions"], first["wave_positions"]) == (
        "interrupted",
        16,
        8,
    )
    intent = read_json((root / record["file"]).with_name("intent.json"))
    original = read_json((source.download / record["file"]).with_name("intent.json"))
    for key in (
        "turn_id",
        "source_row",
        "user_ordinal",
        "generation_seed",
        "prompt_token_ids",
        "parent_markers",
        "continuity",
    ):
        assert intent[key] == original[key]
    assert intent["capture_id"] != original["capture_id"]
    assert intent["queue_sha256"] != original["queue_sha256"]
    accepted = (root / record["file"]).with_name("accepted.json")
    original_digest = file_sha(accepted)
    second = write(bounded, 0, root, engine)
    assert (second["status"], second["wave_positions"]) == ("family_boundary", 16)
    assert file_sha(accepted) == original_digest
    assert [r.turn.turn_id for b in engine.batches for r in b] == [
        record["family"] + ":t1",
        record["family"] + ":t2",
    ]
    assert write(bounded, 0, root, engine)["status"] == "finished"
    origin = WaveOrigin(root, second["journal_sha256"])
    assert inspect_wave_origin(bounded, 0, root) == origin
    merged = merge_wave_capture(bounded, {0: origin}, tmp_path / "snapshot", snapshot=True)
    assert (
        merged["fresh_positions"],
        merged["publication"],
        merged["shards"]["shard-00"]["overshoot_positions"],
    ) == (32, "snapshot", 15)
    bad = tmp_path / "copy"
    shutil.copytree(root, bad)
    turn = bad / record["file"]
    shutil.copytree(turn.parent, turn.parent.with_name("attempt-0002"))
    with pytest.raises(ValueError, match="different writer root"):
        write(bounded, 0, bad, engine)
    with pytest.raises(ValueError, match="different writer root"):
        write(bounded, 0, tmp_path / "empty-replay", engine)
    with pytest.raises(ValueError, match="Repeated delivery"):
        inspect_wave_origin(bounded, 0, bad)
    with pytest.raises(ValueError, match="journal digest differs"):
        merge_wave_capture(
            bounded, {0: replace(origin, root=bad)}, tmp_path / "duplicate", snapshot=True
        )
    hold = next(root.rglob("hold.json"))
    hold.unlink()
    with pytest.raises(ValueError, match="Previously acknowledged"):
        write(bounded, 0, root, engine)


def test_cross_origin_and_pin_corruption_cannot_admit_or_publish(
    run: WaveRun, tmp_path: Path, engine: Engine
) -> None:
    root = tmp_path / "wave"
    bounded = replace(run, target_positions=1)
    result = write(bounded, 2, root, engine)
    origin = WaveOrigin(root, result["journal_sha256"])
    assert result["status"] == "family_boundary"
    with pytest.raises(ValueError, match=r"Unexpected entry|Conflicting immutable evidence"):
        write(replace(bounded, wave_id=str(uuid4())), 2, root, engine)
    with pytest.raises(ValueError, match="digest differs"):
        write(replace(bounded, receipt_sha256="0" * 64), 2, tmp_path / "fake", engine)
    with pytest.raises(ValueError, match="Overlapping or repeated"):
        merge_wave_capture(bounded, {2: origin, 3: origin}, tmp_path / "alias", snapshot=True)
    with pytest.raises(ValueError, match="overlaps its inputs"):
        write(bounded, 0, run.pilot_roots[0] / "new", engine)
    (marker,) = root.rglob("accepted.json")
    connector = marker.with_name("connector.safetensors")
    with connector.open("r+b") as handle:
        handle.write(b"broken")
    with pytest.raises(ValueError, match="Invalid acceptance marker"):
        merge_wave_capture(bounded, {2: origin}, tmp_path / "corrupt", snapshot=True)
    assert not (tmp_path / "corrupt").exists()


def test_ambiguous_attempt_is_never_reenqueued(
    run: WaveRun, tmp_path: Path, engine: Engine
) -> None:
    root = tmp_path / "wave"
    engine.mode = "intent"
    with pytest.raises(OSError, match="pre-enqueue"):
        write(run, 2, root, engine, 1)
    assert len(list(root.rglob("intent.json"))) == 1
    engine.mode = "normal"
    result = write(run, 2, root, engine, 1)
    assert result["status"] == "reconcile_origin"
    assert result["wave_positions"] == 0
    assert not engine.batches


def test_reject_once_then_continue_in_admission_order(
    run: WaveRun, tmp_path: Path, engine: Engine
) -> None:
    bounded = replace(run, target_positions=41)
    eligible = [f.turns[0] for f in bounded.authenticate()[0].families if f.next_ordinal == 0]
    first, second = eligible[:2]
    engine.retain_rows = {second.source_row}
    root = tmp_path / "wave"
    end = write(bounded, 0, root, engine)
    assert end["status"] == "family_boundary"
    assert (end["pilot_positions"], end["wave_positions"]) == (40, 8)
    assert [(r.turn.turn_id, r.turn.generation_seed) for b in engine.batches for r in b] == [
        (first.turn_id, first.generation_seed),
        (second.turn_id, second.generation_seed),
    ]
    assert first.admission_order == 1000
    assert set(end["wave_barriers"]) == {first.turn_id}
    with lock_root(root, write=True), pytest.raises(BlockingIOError):
        write(bounded, 0, root, engine)
    assert write(bounded, 0, root, engine)["status"] == "finished"
    shutil.rmtree(root / "shard-00/turns" / first.turn_id)
    with pytest.raises(ValueError, match="Previously acknowledged"):
        write(bounded, 0, root, engine)
    assert len(engine.batches) == 2


def test_recover_whole_connector_before_marker_without_new_generation(
    run: WaveRun, tmp_path: Path, engine: Engine
) -> None:
    bounded = replace(run, target_positions=1)
    root = tmp_path / "wave"

    def crash_before_marker() -> None:
        if any(root.rglob("connector.safetensors")) and not any(root.rglob("accepted.json")):
            raise OSError("crash before publication")

    with pytest.raises(OSError, match="crash before publication"):
        write_wave_shard(
            bounded,
            2,
            root,
            engine=engine,
            deadline=time.monotonic() + 300,
            commit=crash_before_marker,
        )
    (path,) = root.rglob("connector.safetensors")
    digest = file_sha(path)
    generator = read_json(path.with_name("intent.json"))["invocation_id"]
    before = inspect_wave_origin(bounded, 2, root)
    retry = write(bounded, 2, root, engine)
    assert retry["accepted_this_invocation"] == 0
    assert retry["wave_positions"] == 8
    assert retry["recovered_events"] == retry["observed_committed_events"]
    assert retry["invocation_id"] != generator
    assert file_sha(path) == digest
    assert len(engine.batches) == 1
    assert retry["journal_sha256"] != before.journal_sha256


def test_wave_cap_stops_before_copy_and_restart(
    run: WaveRun, tmp_path: Path, engine: Engine
) -> None:
    bounded = replace(run, target_positions=1, shard_byte_limit=2 * 2**20 + 100_000)
    root = tmp_path / "wave"
    result = write(bounded, 2, root, engine)
    assert result["status"] == "storage_limit"
    assert result["wave_positions"] == 0
    assert list(root.rglob("storage-stop.json"))
    assert list(root.rglob("storage.json"))
    assert not list(root.rglob("connector.safetensors"))
    assert write(bounded, 2, root, engine)["status"] == "reconcile_origin"
    assert len(engine.batches) == 1


class LongReplyEngine(Engine):
    """Emit a sparse, finite BF16 spool tensor and all real-format IDs for one long reply."""

    def next_completions(self, deadline: float, progress: Callable[[], None]) -> list[Completion]:
        key = next(iter(self.live))
        req = self.live.pop(key)
        prompt = req.prompt.ids
        ids = [10388, 154842, *([1685] * (MAX_OUTPUT - 3)), 154827]
        stored_ids = prompt + ids[:-1]
        size = len(stored_ids)
        header = json.dumps(
            {
                "token_ids": {"dtype": "I64", "shape": [size], "data_offsets": [0, 8 * size]},
                "hidden_states": {
                    "dtype": "BF16",
                    "shape": [size, 3, 4096],
                    "data_offsets": [8 * size, (8 + 24576) * size],
                },
            }
        ).encode()
        header += b" " * (-len(header) % 8)
        path = self.spool / f"{key}.safetensors"
        with path.open("xb") as file:
            file.write(
                struct.pack("<Q", len(header)) + header + struct.pack(f"<{size}q", *stored_ids)
            )
            file.truncate(8 + len(header) + (8 + 24576) * size)
        return [Completion(key, prompt, ids, "stop", 154827, path, _probe_fixture(prompt, ids))]


def test_real_format_one_million_stops_after_the_crossing_family(
    run: WaveRun, tmp_path: Path
) -> None:
    if os.environ.get("GLM_WAVE_MILLION") != "1":
        pytest.skip("Set GLM_WAVE_MILLION=1 for the 25 GB local fixture.")
    engine = LongReplyEngine(tmp_path, Renderer(REFERENCE_ASSETS))
    root = tmp_path / "wave"
    result = write(run, 2, root, engine)
    assert (result["status"], result["wave_positions"], result["observed_committed_turns"]) == (
        "family_boundary",
        1_015_808,
        31,
    )
    sent = [r.turn.turn_id for batch in engine.batches for r in batch]
    assert len(sent) == len(set(sent)) == 31
    assert write(run, 2, root, engine)["status"] == "finished"
    assert [r.turn.turn_id for batch in engine.batches for r in batch] == sent
    put_json(
        tmp_path / "one-million.json",
        {
            "dispatch_authorized": False,
            "fixture_only": True,
            "fresh_positions": result["wave_positions"],
            "overshoot": result["wave_positions"] - run.target_positions,
            "peak_shard_bytes": result["observed_peak_shard_bytes"],
            "turn_ids": sent,
        },
    )
