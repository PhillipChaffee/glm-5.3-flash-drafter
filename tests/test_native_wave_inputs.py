"""Offline import, source order, origin identity and family-boundary tests for the ten shards."""

from __future__ import annotations

import os
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, replace
from importlib import import_module
from pathlib import Path

import pytest

from gpu.modal_workers.calibration_contract import (
    SOURCE_REVISION,
    Turn,
    file_sha,
    put_json,
    read_json,
)
from gpu.modal_workers.calibration_history import Prompt
from gpu.modal_workers.calibration_queue import load_queue
from gpu.modal_workers.calibration_window import FamilyBalance
from gpu.modal_workers.native_capture import NATIVE_CAPTURE_MANIFEST, NativeCaptureRecord
from gpu.modal_workers.native_wave_imports import (
    CAPTURE_RECIPE_SHA256,
    NativeFile,
    read_verified_pilot,
    unique_native_files,
)
from gpu.modal_workers.native_wave_inputs import (
    TRAIN_SHARDS,
    WaveFamily,
    WaveShard,
    load_wave_shard,
    stage_wave_inputs,
)

FIXTURE_RUN = "0ad64480-6c7e-4825-99a0-65429e2ec420"


@dataclass(frozen=True)
class Source:
    batch: Path
    queues: Path
    download: Path

    def stage(self, output: Path, *roots: Path) -> str:
        return stage_wave_inputs(
            self.batch,
            output,
            pilot_queues=self.queues,
            pilot_downloads=roots or [self.download],
            expected_capture_id=FIXTURE_RUN,
        )

    def copy_one_family(self, dest: Path, shard: str, ids: list[str]) -> None:
        original = self.download / shard
        target = dest / shard
        (target / "turns").mkdir(parents=True)
        shutil.copy2(self.download / "calibration-run.json", dest)
        for name in ("owner.json", "recipe.json"):
            shutil.copy2(original / name, target)
        shutil.copytree(original / "invocations", target / "invocations")
        for turn_id in ids:
            shutil.copytree(original / "turns" / turn_id, target / "turns" / turn_id)


@pytest.fixture(scope="module")
def source() -> Source:
    names = ("GLM_CALIBRATION_BATCH", "GLM_PILOT_QUEUES", "GLM_PILOT_FIXTURE")
    if not all(os.environ.get(n) for n in names):
        pytest.skip("Set GLM_CALIBRATION_BATCH, GLM_PILOT_QUEUES and GLM_PILOT_FIXTURE.")
    for name in ("tokenizers", "safetensors", "duckdb", "jinja2"):
        pytest.importorskip(name)
    pytest.importorskip("torch").set_num_threads(1)
    return Source(*(Path(os.environ[n]).resolve(strict=True) for n in names))


@pytest.fixture(scope="module")
def snapshot(source: Source, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    output = tmp_path_factory.mktemp("wave") / "full"
    return output, source.stage(output)


def _assert_frozen_sources(families: list[WaveFamily], batch: Path, shard: str) -> None:
    # Read the release's source table directly, independently of the adapter's joins.
    with import_module("duckdb").connect() as db:
        rows = db.execute(
            """SELECT logical_turn_id, user_content, offline_opening_ids, generation_seed,
                      admission_order, shard_admission_order
               FROM read_parquet(?) WHERE split='train' ORDER BY admission_order, user_ordinal""",
            [str(batch / "data/train" / f"{shard}.parquet")],
        ).fetchall()
    assert [
        (
            t.turn_id,
            t.user_content,
            t.offline_opening_ids,
            t.generation_seed,
            t.admission_order,
            t.shard_admission_order,
        )
        for f in families
        for t in f.turns
    ] == rows


def test_full_handoff_has_source_inputs_and_never_requeues_settled_pilot(
    snapshot: tuple[Path, str], source: Source
) -> None:
    output, digest = snapshot
    receipt = read_json(output / "wave-inputs.json")
    assert receipt["dispatch_authorized"] is False
    assert receipt["pilot_complete"] is True
    assert (receipt["pilot_attempted_families"], receipt["remaining_position_target"]) == (
        200,
        9_999_952,
    )
    assert sorted(receipt["shards"]) == list(TRAIN_SHARDS)
    order: list[tuple[int, str]] = []
    for i, name in enumerate(TRAIN_SHARDS):
        shard = load_wave_shard(output, i, receipt_sha256=digest)
        staged = read_json(output / f"wave-{name}.json")
        assert staged["dispatch_authorized"] is False
        assert staged["source_turn_ids"] == [t.turn_id for f in shard.families for t in f.turns]
        summary = shard.summary()
        assert summary["families"] == 480
        assert summary["credited_positions"] == [40, 8, *([0] * 8)][i]
        _assert_frozen_sources(shard.families, source.batch, name)
        order.extend((f.turns[0].admission_order, f.balance.family_id) for f in shard.families)
        assert [f.turns[0].shard_admission_order for f in shard.families] == list(range(480))
        for turn, prompt in shard.next_inputs():
            assert turn.admission_order >= 200
            assert prompt.ids == turn.offline_opening_ids
    assert sorted(order) == list(enumerate(receipt["admission_family_ids"]))
    assert len(order) == 4800
    assert (receipt["reviewed_turns"], receipt["remaining_possible_turns"]) == (5891, 5645)


def test_settled_prefixes_keep_the_held_and_rejected_descendants(
    snapshot: tuple[Path, str],
) -> None:
    output, digest = snapshot
    states: Counter[str] = Counter()
    for index in (0, 1):
        shard = load_wave_shard(output, index, receipt_sha256=digest)
        assert shard.pilot is not None
        states.update(r["state"] for r in shard.pilot.outcomes.values())
        assert {f.reason for f in shard.families if f.state == "rejected"} == {"length"}
        assert all(f.next_input() is None for f in shard.families[:100])
    assert states == {
        "committed": 6,
        "held": 1,
        "held_ancestor": 1,
        "rejected": 196,
        "rejected_ancestor": 42,
    }


def test_accepted_records_keep_the_real_owner_marker_engine_ids_and_reasoning(
    snapshot: tuple[Path, str], source: Source
) -> None:
    output, digest = snapshot
    refs = []
    training: list[Turn] = []
    original = read_json(source.download / NATIVE_CAPTURE_MANIFEST)
    for index in (0, 1):
        shard = load_wave_shard(output, index, receipt_sha256=digest)
        training.extend(t for f in shard.families for t in f.turns)
        assert shard.pilot is not None
        for ref in shard.pilot.native_files():
            refs.append(ref)
            assert ref.origin_manifest_sha256 == original["manifest_sha256"]
            path = ref.resolve_connector(source.download)
            intent, ack, final = (
                read_json(path.with_name(f"{n}.json")) for n in ("intent", "enqueued", "final")
            )
            row = shard.pilot.outcomes[ref.record.record_id]
            assert ref.owner == read_json(source.download / shard.name / "owner.json")
            assert ref.owner["queue_sha256"] == file_sha(source.queues / f"{shard.name}.json")
            assert row["ancestor"] == {
                "marker_sha256": file_sha(path.with_name("accepted.json")),
                "parent_markers": intent["parent_markers"],
                "prompt_token_ids": final["prompt_token_ids"],
                "output_token_ids": final["output_token_ids"],
            }
            assert 154842 in row["ancestor"]["output_token_ids"][:-1]
            attempt = row["attempts"][-1]
            assert (attempt["invocation_id"], attempt["internal_id"], attempt["external_id"]) == (
                intent["invocation_id"],
                ack["internal_id"],
                final["request_id"],
            )
            assert len(row["ancestor"]["output_token_ids"]) == row["retained_positions"]
    assert [
        asdict(f.record) for f in unique_native_files(reversed(refs), training=training)
    ] == original["records"]


def test_partial_roots_in_either_order_continue_exactly_the_verified_prefix(
    source: Source, tmp_path: Path
) -> None:
    records = read_json(source.download / NATIVE_CAPTURE_MANIFEST)["records"]
    second = next(r for r in records if r["record_id"].endswith(":t1"))
    family = second["family"]
    first = next(r for r in records if r["file"].startswith("shard-01/"))
    left, right = tmp_path / "a", tmp_path / "b"
    source.copy_one_family(left, "shard-00", [family + ":t0"])
    source.copy_one_family(right, "shard-01", [first["record_id"]])
    output = tmp_path / "reverse"
    digest = source.stage(output, right, left)
    assert source.stage(tmp_path / "forward", left, right) == digest
    receipt = read_json(output / "wave-inputs.json")
    assert receipt["pilot_complete"] is False
    assert receipt["pilot_attempted_families"] == 2
    assert receipt["credited_positions"] == 16
    shard = load_wave_shard(output, 0, receipt_sha256=digest)
    (turn, prompt), *others = list(shard.next_inputs())
    assert turn.turn_id == second["record_id"]
    assert all(t.user_ordinal == 0 for t, _ in others)
    original = (source.download / second["file"]).with_name("intent.json")
    intent = read_json(original)
    assert prompt == Prompt(
        intent["prompt_token_ids"], intent["parent_markers"], intent["continuity"]
    )
    assert 154842 in prompt.ids
    assert turn.generation_seed == intent["generation_seed"]
    assert not any((p / NATIVE_CAPTURE_MANIFEST).exists() for p in (left, right))
    with pytest.raises(ValueError, match="Duplicate pilot owner across roots"):
        source.stage(tmp_path / "overlap", left, source.download)
    assert not (tmp_path / "overlap").exists()
    invocation = next((left / "shard-00/invocations").iterdir()).name
    (right / "shard-01/invocations" / invocation).mkdir()
    with pytest.raises(ValueError, match="Duplicate pilot invocation across roots"):
        source.stage(tmp_path / "reused-invocation", left, right)


def test_unmarked_tensor_keeps_its_original_owner_and_blocks_a_second_attempt(
    source: Source, tmp_path: Path
) -> None:
    records = read_json(source.download / NATIVE_CAPTURE_MANIFEST)["records"]
    successor = next(r for r in records if r["record_id"].endswith(":t1"))
    root = tmp_path / "partial"
    source.copy_one_family(root, "shard-00", [successor["family"] + ":t0", successor["record_id"]])
    marker = (root / successor["file"]).with_name("accepted.json")
    marker.unlink()
    out = tmp_path / "inputs"
    digest = source.stage(out, root)
    shard = load_wave_shard(out, 0, receipt_sha256=digest)
    absent = load_wave_shard(out, 1, receipt_sha256=digest)
    assert absent.summary()["family_states"]["reconcile_origin"] == 100
    assert list(absent.next_inputs()) == []
    assert list(shard.next_inputs()) == []
    assert shard.summary()["credited_positions"] == 8
    assert shard.pilot is not None
    assert shard.pilot.outcomes[successor["record_id"]]["state"] == "recoverable"
    assert not marker.exists()
    assert not (root / NATIVE_CAPTURE_MANIFEST).exists()
    original = next(r for r in records if r["record_id"] == successor["family"] + ":t0")
    (root / original["file"]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Invalid acceptance"):
        source.stage(tmp_path / "damaged", root)
    assert not (tmp_path / "damaged").exists()


def test_tampered_release_and_unlisted_train_input_fail_before_publication(
    source: Source, tmp_path: Path
) -> None:
    batch = tmp_path / "batch"
    shutil.copytree(source.batch, batch)
    local = replace(source, batch=batch)
    extra = batch / "data/train/shard-99.parquet"
    extra.touch()
    with pytest.raises(ValueError, match="Unexpected training shard paths"):
        local.stage(tmp_path / "foreign-shard")
    extra.unlink()
    (batch / "queues/admission/training_order.parquet").write_bytes(b"changed order")
    with pytest.raises(ValueError, match="Release payload differs"):
        local.stage(tmp_path / "changed-admission")
    assert not (tmp_path / "changed-admission").exists()


def test_receipt_pin_and_pilot_loader_reject_a_changed_or_renamed_wave_file(
    snapshot: tuple[Path, str], tmp_path: Path
) -> None:
    output, digest = snapshot
    name = "wave-shard-00.json"
    receipt = "wave-inputs.json"
    shutil.copy2(output / name, tmp_path / "shard-00.json")
    with pytest.raises(ValueError, match="digest differs"):
        load_queue(tmp_path / "shard-00.json")
    body = read_json(output / name)
    body["families"][0]["turns"][0]["split"] = "val"
    put_json(tmp_path / name, body)
    shutil.copy2(output / receipt, tmp_path)
    with pytest.raises(ValueError, match="digest differs"):
        load_wave_shard(tmp_path, 0, receipt_sha256=digest)
    changed = read_json(tmp_path / receipt)
    changed["shards"]["shard-00"]["file_sha256"] = file_sha(tmp_path / name)
    put_json(tmp_path / receipt, changed, replace=True)
    with pytest.raises(ValueError, match="digest differs"):
        load_wave_shard(tmp_path, 0, receipt_sha256=digest)


def test_capture_identity_and_foreign_pilot_queue_fail_before_import(
    source: Source, tmp_path: Path
) -> None:
    empty = tmp_path / "different-run"
    empty.mkdir()
    put_json(empty / "calibration-run.json", {"capture_id": "7ab31bad-7acd-41e9-812d-5d0cc320ed73"})
    training = {
        t.turn_id: t
        for n in TRAIN_SHARDS[:2]
        for t in load_queue(source.queues / f"{n}.json").turns
    }
    with pytest.raises(ValueError, match="Unexpected pilot capture UUID"):
        read_verified_pilot(
            source.queues, [empty, source.download], training, expected_capture_id=FIXTURE_RUN
        )
    queues = tmp_path / "foreign"
    shutil.copytree(source.queues, queues)
    (queues / "shard-01.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Staged queue digest differs"):
        read_verified_pilot(queues, [empty], training, expected_capture_id=FIXTURE_RUN)


def _turn(name: str, ordinal: int) -> Turn:
    return Turn(
        name,
        "test",
        17,
        ordinal,
        ordinal * 2,
        "math",
        "train",
        0,
        0,
        0,
        0,
        0,
        "u",
        "h",
        2,
        [17] if not ordinal else None,
    )


def test_full_last_family_crosses_one_million_without_starting_another() -> None:
    credited = WaveFamily(
        [_turn("credit", 0)], FamilyBalance("credit", 999_800, 0, started=True), "complete"
    )
    active = WaveFamily(
        [_turn("active", i) for i in range(3)],
        FamilyBalance("active", 75, 2, started=True),
        "eligible",
        next_ordinal=1,
        successor_prompt=Prompt([44], ["first"], "test"),
    )
    fresh = WaveFamily(
        [_turn("fresh", 0)], FamilyBalance("fresh", 0, 1, started=False), "eligible", next_ordinal=0
    )
    initial = WaveShard("shard-00", [credited, active, fresh], None)
    assert [t.turn_id for t, _ in initial.next_inputs()] == ["active:t1"]
    final_turn = replace(
        active, next_ordinal=2, balance=FamilyBalance("active", 220, 1, started=True)
    )
    crossed = replace(initial, families=[credited, final_turn, fresh])
    assert [t.turn_id for t, _ in crossed.next_inputs()] == ["active:t2"]
    finished = replace(
        active,
        next_ordinal=None,
        balance=FamilyBalance("active", 285, 0, started=True),
        state="complete",
    )
    stopped = replace(initial, families=[credited, finished, fresh])
    assert list(stopped.next_inputs()) == []
    assert stopped.summary()["overshoot_positions"] == 85
    assert stopped.summary()["remaining_position_target"] == 0


def test_global_manifest_join_rejects_duplicate_turn_even_with_new_file_and_owner() -> None:
    record = NativeCaptureRecord(
        record_id="a:t0",
        family="a",
        split="train",
        domain="math",
        file="a.safetensors",
        file_sha256="1" * 64,
        prompt_len=2,
        output_len=2,
        terminal_label=154827,
        finish_reason="stop",
        stop_reason=154827,
        token_ids_sha256="2" * 64,
    )
    owner = {
        "capture_id": "first",
        "shard": "shard-00",
        "capture_recipe_sha256": CAPTURE_RECIPE_SHA256,
    }
    turn = _turn("a", 0)
    ref = NativeFile(owner, None, "3" * 64, (), SOURCE_REVISION, turn.source_row, 0, record)
    foreign = replace(
        ref, owner={**owner, "capture_id": "other"}, record=replace(record, file="new.safetensors")
    )
    with pytest.raises(ValueError, match="Duplicate logical turn"):
        unique_native_files([ref, foreign], training=[turn])
    alias = replace(foreign, record=replace(record, record_id="b:t0", family="b"))
    with pytest.raises(ValueError, match="Duplicate logical turn"):
        unique_native_files([alias, ref], training=[turn])
    with pytest.raises(ValueError, match="Foreign source, recipe, split"):
        unique_native_files([replace(ref, record=replace(record, split="val"))], training=[turn])
    with pytest.raises(ValueError, match="outside frozen training membership"):
        unique_native_files([alias], training=[turn])
    followup = _turn("a", 1)
    continuation = replace(
        foreign,
        record=replace(record, record_id=followup.turn_id),
        user_ordinal=1,
        accepted_sha256="4" * 64,
        parent_markers=(ref.accepted_sha256,),
    )
    assert unique_native_files([continuation, ref], training=[turn, followup]) == [
        ref,
        continuation,
    ]
    for prefix in ([], [replace(ref, accepted_sha256="5" * 64)]):
        with pytest.raises(ValueError, match="Missing or different accepted parent"):
            unique_native_files([*prefix, continuation], training=[turn, followup])
