"""Exercise the production callable and independent readback on a CPU, without a launcher."""

from __future__ import annotations

import os
import shutil
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from test_calibration_capture import Engine, _family

from glm_flash_drafter.features import CANONICAL_ARMS
from gpu.modal_workers import fixed_clock_inputs as inputs
from gpu.modal_workers import fixed_clock_wave as worker
from gpu.modal_workers.calibration_contract import (
    GENERATION_RECIPE,
    RELEASE,
    SOURCE_REVISION,
    Json,
    file_sha,
    put_json,
    read_json,
)
from gpu.modal_workers.calibration_history import Renderer
from gpu.modal_workers.calibration_journal import check_time
from gpu.modal_workers.calibration_queue import generation_seed
from gpu.modal_workers.calibration_readback import REFERENCE_ASSETS
from gpu.modal_workers.calibration_storage import HOST_RESERVE_BYTES, logical_bytes
from gpu.modal_workers.fixed_clock_core import CorePause
from gpu.modal_workers.native_capture import (
    NativeCaptureReader,
    NativeCaptureRecord,
    seal_native_capture,
)
from gpu.modal_workers.native_wave_imports import CAPTURE_RECIPE_SHA256
from gpu.modal_workers.native_wave_journal import journal_sha256

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from gpu.modal_workers.calibration_contract import Turn
    from gpu.modal_workers.calibration_engine import Completion, Request


@dataclass
class Trial:
    root: Path
    queue: Path
    families: list[list[Turn]]
    engine: Engine
    clock: list[float]
    wave_id: str

    def args(self) -> Json:
        return {
            "queue_path": str(self.queue),
            "queue_sha256": file_sha(self.queue),
            "wave_id": self.wave_id,
            "output_root": str(self.root),
            "assets_path": str(REFERENCE_ASSETS),
        }

    def run(self, *, seconds: int = 50_000, commit: Callable[[], None] = lambda: None) -> Json:
        return worker.run_fixed_clock_shard(
            **self.args(), weights_path="fixture", deadline=self.clock[0] + seconds, commit=commit
        )

    def read(self) -> Json:
        return worker.read_fixed_clock_shard(**self.args())

    def id(self, row: int, ordinal: int = 0) -> str:
        return self.families[row][ordinal].turn_id


class ClockEngine(Engine):
    def begin_fixed_clock_window(self, deadline: float) -> None:
        check_time(deadline)

    def freeze_fixed_clock_window(
        self, expected: dict[str, str], deadline: float
    ) -> list[Completion]:
        check_time(deadline)
        assert expected == {"internal-" + e: e for e in self.live}
        return []

    def abort_frozen_window(self, expected: dict[str, str], deadline: float) -> CorePause:
        check_time(deadline)
        assert expected == {"internal-" + e: e for e in self.live}
        self.abort(list(expected))
        return CorePause(
            str(uuid4().int >> 64),
            time.monotonic(),
            expected.copy(),
            str(uuid4().int >> 64),
            time.monotonic(),
            time.monotonic(),
            deadline,
        )


@pytest.fixture(scope="module")
def renderer() -> Renderer:
    for name in ("jinja2", "tokenizers", "safetensors.torch"):
        pytest.importorskip(name)
    pytest.importorskip("torch").set_num_threads(1)
    return Renderer(REFERENCE_ASSETS)


@pytest.fixture
def stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, renderer: Renderer
) -> Callable[..., Trial]:
    engine = ClockEngine(tmp_path, renderer)
    clock = [100.0]

    @contextmanager
    def open_fake(weights: Path, assets: Path) -> Iterator[Engine]:
        engine.starts += 1
        yield engine

    monkeypatch.setattr(worker, "open_engine", open_fake)
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    def build(
        texts: list[list[str]],
        *,
        prior: int = 244_258,
        excluded: tuple[tuple[int, int], ...] = (),
        cap: int = 100_000_000,
        function: int = 32_742,
    ) -> Trial:
        root, folder = tmp_path / "capture", tmp_path / "inputs"
        root.mkdir()
        folder.mkdir()
        wave_id = str(uuid4())
        put_json(root / "calibration-run.json", {"capture_id": wave_id})
        families = [
            [
                replace(
                    t,
                    generation_seed=generation_seed(t.family_id, t.user_ordinal),
                    admission_order=200 + i,
                )
                for t in _family(renderer, 0, i, text)
            ]
            for i, text in enumerate(texts)
        ]
        shard = "shard-00"
        index = folder / ("index-" + shard + ".json")
        put_json(
            index,
            {
                "schema": "fixed-clock-price-index-v1",
                "train_shard": shard,
                "pilot_credit_positions": prior,
                "already_attempted_family_ids": [],
                "remaining_family_ids_in_admission_order": [f[0].family_id for f in families],
            },
        )
        limits = {
            "credit": prior,
            "budgeted_volume_bytes_including_in_progress_writes": cap,
            "maximum_function_seconds": function,
            "price_index_sha256": file_sha(index),
            "families_remaining": len(families),
            "remaining_candidate_turns": sum(map(len, families)),
        }
        estimate = folder / "estimate.json"
        put_json(estimate, {"shards": {shard: limits}})
        monkeypatch.setattr(inputs, "ESTIMATE_SHA256", file_sha(estimate))
        queue = folder / (shard + ".json")
        put_json(
            queue,
            {
                "schema": "batch001-fixed-clock-wave-queue-v1",
                "shard": shard,
                "logical_shard": 0,
                "split": "train",
                "release_sha256": RELEASE,
                "source_revision": SOURCE_REVISION,
                "capture_recipe_sha256": CAPTURE_RECIPE_SHA256,
                "generation_recipe_sha256": GENERATION_RECIPE,
                "estimate_sha256": file_sha(estimate),
                "operator_approval_sha256": inputs.APPROVAL_SHA256,
                "prior_manifest_sha256": inputs.PRIOR_MANIFEST,
                "prior_positions": prior,
                "target_positions": 1_000_000,
                "window_seconds": 4800,
                "shard_byte_limit": cap,
                "function_limit_seconds": function,
                "source_index_sha256": file_sha(index),
                "excluded_review_turn_ids": [families[i][n].turn_id for i, n in excluded],
                "turns": [asdict(t) for f in families for t in f],
            },
        )
        return Trial(root, queue, families, engine, clock, wave_id)

    return build


def _cut_second_step(trial: Trial, monkeypatch: pytest.MonkeyPatch) -> list[float]:
    engine = trial.engine
    normal = engine.next_completions
    steps: list[float] = []

    def decode(deadline: float, progress: Callable[[], None]) -> list[Completion]:
        steps.append(deadline)
        if len(steps) == 1:
            waiting = {k: v for k, v in engine.live.items() if v.turn.source_row not in (0, 2, 3)}
            engine.live = {k: v for k, v in engine.live.items() if k not in waiting}
            finished = normal(deadline, progress)
            engine.live.update(waiting)
            return finished
        if len(steps) == 2:
            trial.clock[0] = deadline
            check_time(deadline)
        return normal(deadline, progress)

    monkeypatch.setattr(engine, "next_completions", decode)
    return steps


def test_window_rollover_keeps_prefixes_skips_cutoffs_and_reopens_once(
    stage: Callable[..., Trial],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    trial = stage(
        [
            ["Opener.", "What is a proton made of?", "Depends on the cutoff."],
            ["Held opening.", "Depends on held opening."],
            ["Accepted.", "Held follow-up.", "Depends on held follow-up."],
            ["Another.", "Can you expand your last example?", "Depends on the review."],
            ["Slow.", "Depends on the slow reply."],
            *[[f"Opening {i}."] for i in range(5, 25)],
        ],
        excluded=((1, 0), (2, 1)),
    )
    steps = _cut_second_step(trial, monkeypatch)
    engine = trial.engine
    control = trial.run()
    assert control["status"] == "complete"
    assert "wave_positions" not in control
    assert engine.starts == 1
    assert steps == [4840.0, 4840.0, 9580.0]
    assert [len(batch) for batch in engine.batches] == [16, 3, 6]
    assert [r.turn.source_row for r in engine.batches[-1]] == list(range(19, 25))
    sent = [r.turn.turn_id for b in engine.batches for r in b]
    assert len(sent) == len(set(sent)) == 25
    assert {
        trial.id(0, 2),
        trial.id(1),
        trial.id(1, 1),
        trial.id(2, 1),
        trial.id(2, 2),
        trial.id(3, 1),
        trial.id(3, 2),
        trial.id(4, 1),
    }.isdisjoint(sent)
    expected = {trial.id(i) for i in [0, 2, 3, *range(19, 25)]}
    result = trial.read()
    assert (
        result["status"],
        result["retained_replies"],
        result["wave_positions"],
        result["total_positions"],
    ) == ("verified", 9, 72, 244_330)
    assert {r["record"]["record_id"] for r in result["native_files"]} == expected
    assert result["counts"]["budget_cutoff_attempts"] == 16
    assert result["counts"]["cutoff_ancestor_turns"] == 2
    assert result["counts"]["held_turns"] == result["counts"]["held_ancestor_turns"] == 3
    assert len(result["source_order"]) == sum(map(len, trial.families))
    assert len(list(trial.root.rglob("review-packet.json"))) == 1
    for cutoff in trial.root.rglob("cutoff.json"):
        assert read_json(cutoff)["enqueue_sha256"] == file_sha(cutoff.with_name("enqueued.json"))
    unchanged = journal_sha256(trial.root)
    assert trial.run()["status"] == "already_claimed"
    assert engine.starts == 1
    assert trial.read() == result
    assert journal_sha256(trial.root) == unchanged
    trainer = tmp_path / "trainer"
    shutil.copytree(trial.root, trainer)
    _read_trainer_seal(trainer, result)
    with (trial.root / result["native_files"][0]["record"]["file"]).open("r+b") as f:
        f.write(b"broken")
    with pytest.raises(ValueError, match="Invalid acceptance marker"):
        trial.read()


def _read_trainer_seal(trainer: Path, result: Json) -> None:
    records = [NativeCaptureRecord(**r["record"]) for r in result["native_files"]]
    assert (
        seal_native_capture(trainer, records, capture_recipe_sha256=CAPTURE_RECIPE_SHA256)
        == result["manifest_sha256"]
    )
    reader = NativeCaptureReader(trainer, CANONICAL_ARMS["A"])
    try:
        for i, sample in reader.iter_split("train"):
            r = records[i]
            assert sample.record_id == r.record_id
            assert sample.token_ids[-1] == r.terminal_label == 154827
            assert sample.loss_mask == (0,) * r.prompt_len + (1,) * r.output_len
            assert sample.hidden_states.shape == (len(sample.token_ids) - 1, 3, 4096)
    finally:
        reader.close()


def test_prior_credit_crosses_one_million_and_drains_the_crossing_family(
    stage: Callable[..., Trial],
) -> None:
    trial = stage(
        [["Crossing.", "What is a proton made of?"], ["Must stay pending."]], prior=999_996
    )
    assert trial.run()["status"] == "family_boundary"
    result = trial.read()
    assert [r.turn.turn_id for b in trial.engine.batches for r in b] == [
        trial.id(0),
        trial.id(0, 1),
    ]
    assert result["total_positions"] == 1_000_012
    assert result["wave_positions"] == 16
    assert {row["turn_id"]: row["state"] for row in result["source_order"]}[
        trial.id(1)
    ] == "pending"


@pytest.mark.parametrize(("seconds", "expected"), [(37, [118.5]), (50_000, [4840, 5040]), (0, [])])
def test_whichever_deadline_is_shorter_stops_live_work(
    stage: Callable[..., Trial],
    monkeypatch: pytest.MonkeyPatch,
    seconds: int,
    expected: list[float],
) -> None:
    trial = stage([[f"Opening {i}."] for i in range(45)], function=5000)
    deadlines = []

    def expire(deadline: float, progress: Callable[[], None]) -> list[Completion]:
        deadlines.append(deadline)
        trial.clock[0] = deadline
        check_time(deadline)
        raise AssertionError("Passed an expired deadline.")

    monkeypatch.setattr(trial.engine, "next_completions", expire)
    assert trial.run(seconds=seconds)["status"] == "deadline"
    result = trial.read()
    assert deadlines == expected
    assert trial.engine.starts == bool(expected)
    assert result["status"] == "verified"
    assert result["wave_positions"] == 0
    assert result["counts"].get("budget_cutoff_attempts", 0) == 16 * len(expected)
    assert not trial.engine.live


def test_lost_enqueue_acknowledgement_never_becomes_a_clock_cutoff(
    stage: Callable[..., Trial],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trial = stage([["First."], ["Second."]])
    submit = trial.engine.enqueue

    def unknown(batch: list[Request]) -> list[tuple[str, str]]:
        submit(batch)
        raise TimeoutError("No transport acknowledgement.")

    monkeypatch.setattr(trial.engine, "enqueue", unknown)
    assert trial.run()["status"] == "reconcile"
    assert len(list(trial.root.rglob("intent.json"))) == 2
    assert not list(trial.root.rglob("cutoff.json"))
    assert not list(trial.root.rglob("enqueued.json"))
    assert trial.read()["status"] == "reconcile"
    assert trial.read()["native_files"] == []
    assert trial.run()["status"] == "already_claimed"
    assert len(trial.engine.batches) == 1


def test_storage_stop_precedes_partial_file_and_preserves_host_reserve(
    stage: Callable[..., Trial],
) -> None:
    cap = 2 * HOST_RESERVE_BYTES + 90_000
    trial = stage([["Whole reply."]], cap=cap)
    result = trial.run()
    assert result["status"] == "reconcile"
    assert (
        len(list(trial.root.rglob("storage-stop.json")))
        == len(list(trial.root.rglob("storage.json")))
        == 1
    )
    assert not list(trial.root.rglob("connector.partial"))
    assert not list(trial.root.rglob("connector.safetensors"))
    assert logical_bytes(trial.root / "shard-00") + HOST_RESERVE_BYTES < cap
    assert trial.read()["native_files"] == []
    assert trial.run()["status"] == "already_claimed"


def test_length_final_in_reserved_space_ends_collection_without_losing_the_terminal(
    stage: Callable[..., Trial],
) -> None:
    cap = 2 * HOST_RESERVE_BYTES + 70_000
    trial = stage([["Cut off."]], cap=cap)
    assert trial.run()["status"] == "storage_limit"
    result = trial.read()
    assert result["status"] == "verified"
    assert result["counts"]["length_cutoffs"] == 1
    assert result["wave_positions"] == 0
    assert not list(trial.root.rglob("cutoff.json"))
    assert logical_bytes(trial.root / "shard-00") + HOST_RESERVE_BYTES < cap


def test_independent_reader_rejects_a_cutoff_missing_from_its_core_abort_set(
    stage: Callable[..., Trial],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trial = stage([["First."], ["Second."]])

    def expire(deadline: float, progress: Callable[[], None]) -> list[Completion]:
        trial.clock[0] = deadline
        check_time(deadline)
        raise AssertionError("Passed generation cutoff.")

    monkeypatch.setattr(trial.engine, "next_completions", expire)
    control = trial.run(seconds=200)
    assert control["status"] == "deadline"
    directory = trial.root / "shard-00"
    end = directory / "invocations" / control["windows"][0]["invocation_id"] / "end.json"
    window = read_json(end)
    window["core_pause"]["aborted"].popitem()
    put_json(end, window, replace=True)
    terminal = read_json(directory / "end.json")
    terminal["windows"][0]["end_sha256"] = file_sha(end)
    put_json(directory / "end.json", terminal, replace=True)
    with pytest.raises(ValueError, match="Lost or extra core ABORT"):
        trial.read()


@pytest.mark.parametrize("damage", ["unknown_window", "extra_attempt", "cutoff", "stale_digest"])
def test_readback_refuses_conflicting_journal_or_source(
    stage: Callable[..., Trial], damage: str
) -> None:
    trial = stage([["Simple."]])
    assert trial.run()["status"] == "complete"
    args = trial.args()
    if damage == "unknown_window":
        (trial.root / "shard-00/invocations" / str(uuid4())).mkdir()
    elif damage == "extra_attempt":
        (original,) = trial.root.rglob("attempt-0001")
        shutil.copytree(original, original.with_name("attempt-0002"))
    elif damage == "cutoff":
        (original,) = trial.root.rglob("accepted.json")
        put_json(original.with_name("cutoff.json"), {"reason": "deadline"})
    else:
        args["queue_sha256"] = "0" * 64
    with pytest.raises(
        ValueError, match=r"Unknown|Repeated|journal changed|Changed fixed-clock queue"
    ):
        worker.read_fixed_clock_shard(**args)
    assert trial.run()["status"] == "already_claimed"
    assert trial.engine.starts == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prior_manifest_sha256", "f" * 64),
        ("prior_positions", 513_103),
        ("shard_byte_limit", 1_000_000_000),
        ("function_limit_seconds", 86_400),
        ("excluded_review_turn_ids", ["foreign:t0"]),
        ("source_index_sha256", "0" * 64),
    ],
)
def test_rehashed_queue_cannot_change_scope_or_limits(
    stage: Callable[..., Trial], field: str, value: object
) -> None:
    trial = stage([["Opening."]])
    put_json(trial.queue, {**read_json(trial.queue), field: value}, replace=True)
    with pytest.raises(ValueError, match=r"contract|holds"):
        trial.run()
    assert not (trial.root / "shard-00").exists()
    assert trial.engine.starts == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("family_id", "a" * 64),
        ("generation_seed", 42),
        ("domain", "val"),
        ("user_content", "Other."),
        ("admission_order", 199),
        ("user_ordinal", 1),
    ],
)
def test_rehashed_turn_cannot_change_the_frozen_membership_or_contract(
    stage: Callable[..., Trial], field: str, value: object
) -> None:
    trial = stage([["Opening."]])
    row = read_json(trial.queue)
    row["turns"][0][field] = value
    put_json(trial.queue, row, replace=True)
    with pytest.raises(ValueError, match=r"priced families|source|address"):
        trial.run()
    assert trial.engine.starts == 0


def test_opening_id_mismatch_never_opens_the_engine(stage: Callable[..., Trial]) -> None:
    trial = stage([["Opening."]])
    row = read_json(trial.queue)
    row["turns"][0]["offline_opening_ids"][0] = 100
    put_json(trial.queue, row, replace=True)
    assert trial.run()["status"] == "reconcile"
    assert not trial.engine.starts


@pytest.mark.parametrize("lose_spool", [False, True])
def test_delivered_final_at_the_cutoff_keeps_only_verified_bytes(
    stage: Callable[..., Trial], monkeypatch: pytest.MonkeyPatch, lose_spool: bool
) -> None:
    trial = stage([["Opening."], ["Opening two."]])
    normal = trial.engine.next_completions

    def finished_at_cutoff(deadline: float, progress: Callable[[], None]) -> list[Completion]:
        delivered = normal(deadline, progress)
        trial.clock[0] = deadline
        return delivered

    monkeypatch.setattr(trial.engine, "next_completions", finished_at_cutoff)

    def remove_missing_spool() -> None:
        if lose_spool and any(trial.root.rglob("final.json")):
            for path in trial.engine.spool.glob("*.safetensors"):
                path.unlink()

    assert trial.run(commit=remove_missing_spool)["status"] == (
        "reconcile" if lose_spool else "complete"
    )
    assert len(list(trial.root.rglob("final.json"))) == 2
    assert not list(trial.root.rglob("cutoff.json"))
    assert len(list(trial.root.rglob("accepted.json"))) == (0 if lose_spool else 2)
    assert len(trial.read()["native_files"]) == (0 if lose_spool else 2)
    assert trial.run()["status"] == "already_claimed"
    assert len(trial.engine.batches) == 1


def test_unknown_invocation_blocks_the_next_window(
    stage: Callable[..., Trial], monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = stage([[f"Opening {i}."] for i in range(20)])
    root = trial.root / "shard-00/invocations"

    def expire(deadline: float, progress: Callable[[], None]) -> list[Completion]:
        trial.clock[0] = deadline
        check_time(deadline)
        raise AssertionError("Passed the window deadline.")

    def foreign_invocation() -> None:
        if any(root.glob("*/end.json")):
            (root / "eb748052-4621-40e9-8959-8f2a22b9b2fc").mkdir(exist_ok=True)

    monkeypatch.setattr(trial.engine, "next_completions", expire)
    result = trial.run(commit=foreign_invocation)
    assert result["status"] == "reconcile"
    assert "Unknown or missing" in result["detail"]
    assert len(trial.engine.batches) == 1
    assert trial.read()["native_files"] == []


def test_actual_ten_staged_shards_match_the_approved_source_indices() -> None:
    folder = os.environ.get("GLM_FIXED_CLOCK_INPUTS")
    pin = os.environ.get("GLM_FIXED_CLOCK_SOURCE_SHA256")
    if not folder or not pin:
        pytest.skip(
            "Set GLM_FIXED_CLOCK_INPUTS and GLM_FIXED_CLOCK_SOURCE_SHA256 for frozen inputs."
        )
    root = Path(folder).resolve(strict=True)
    manifest = root / "source-manifest.json"
    assert file_sha(manifest) == pin
    staged = read_json(manifest)["shards"]
    sources = [
        inputs.load_fixed_clock_source(str(root / f"{name}.json"), staged[name]["queue_sha256"])
        for name in sorted(staged)
    ]
    turns = [t for source in sources for t in source.queue.turns]
    assert [len(s.queue.families) for s in sources] == [380, 380, *([480] * 8)]
    assert len(turns) == len({t.turn_id for t in turns}) == 5645
    assert len({t.source_row for t in turns}) == len({t.family_id for t in turns}) == 4600
    assert min(t.admission_order for t in turns) >= 200
    assert sum(s.prior_positions for s in sources) == 513_103
    assert all(s.new_position_target + s.prior_positions == 1_000_000 for s in sources)


def test_actual_new_shard_rolls_on_its_pinned_inputs_and_hard_deadline(
    renderer: Renderer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = os.environ.get("GLM_FIXED_CLOCK_INPUTS")
    pin = os.environ.get("GLM_FIXED_CLOCK_SOURCE_SHA256")
    if not folder or not pin:
        pytest.skip("Set the staged fixed-clock input path and manifest digest.")
    queue = Path(folder).resolve(strict=True) / "shard-00.json"
    manifest = queue.with_name("source-manifest.json")
    assert file_sha(manifest) == pin
    queue_sha = read_json(manifest)["shards"]["shard-00"]["queue_sha256"]
    source = inputs.load_fixed_clock_source(str(queue), queue_sha)
    root = tmp_path / "production-shape"
    root.mkdir()
    uid = str(uuid4())
    put_json(root / "calibration-run.json", {"capture_id": uid})
    engine = ClockEngine(tmp_path, renderer)
    clock = [100.0]
    times: list[float] = []
    normal = engine.next_completions

    @contextmanager
    def open_fake(weights: Path, assets: Path) -> Iterator[ClockEngine]:
        engine.starts += 1
        yield engine

    def decode(deadline: float, progress: Callable[[], None]) -> list[Completion]:
        times.append(deadline)
        if len(times) != 1:
            clock[0] = deadline
            check_time(deadline)
        keep = next(iter(engine.live))
        waiting = {k: r for k, r in engine.live.items() if k != keep}
        engine.live = {keep: engine.live[keep]}
        finished = normal(deadline, progress)
        engine.live.update(waiting)
        return finished

    monkeypatch.setattr(worker, "open_engine", open_fake)
    monkeypatch.setattr(engine, "next_completions", decode)
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    trial = Trial(root, queue, source.queue.families, engine, clock, uid)
    assert trial.run(seconds=5000)["status"] == "deadline"
    verified = trial.read()
    assert (engine.starts, times) == (1, [4840, 4840, 5040])
    assert verified["status"] == "verified"
    assert (
        verified["prior_positions"],
        verified["wave_positions"],
        verified["total_positions"],
    ) == (244_258, 8, 244_266)
    assert verified["counts"]["budget_cutoff_attempts"] == 32
    assert len(verified["source_order"]) == 473
    sent = [r.turn.turn_id for b in engine.batches for r in b]
    assert len(sent) == len(set(sent)) == 33
    assert source.excluded.isdisjoint(sent)
    assert verified["native_files"][0]["record"]["record_id"] == sent[0]
