"""Drive two offline workers through the public interface with out-of-order connector results."""

from __future__ import annotations

import json
import os
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from gpu.modal_workers import calibration_capture as capture
from gpu.modal_workers import calibration_queue as q
from gpu.modal_workers import calibration_readback as rb
from gpu.modal_workers.calibration_contract import (
    MAX_OUTPUT,
    Json,
    Turn,
    capture_recipe,
    file_sha,
    put_json,
    read_json,
    sha,
)
from gpu.modal_workers.calibration_engine import Completion, Request
from gpu.modal_workers.calibration_history import Renderer, review_hold
from gpu.modal_workers.calibration_journal import MAX_CONNECTOR_BYTES, copy_connector, shard_owner
from gpu.modal_workers.calibration_storage import HOST_RESERVE_BYTES, MAX_SHARD_BYTES, logical_bytes
from gpu.modal_workers.calibration_wave_plan import stage_wave_plan
from gpu.modal_workers.calibration_window import FamilyBalance, next_families

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def _nothing() -> None:
    pass


def _probe_fixture(prompt: list[int], ids: list[int]) -> list[Json]:
    probes = []
    for k in sorted({0, min(1, len(ids) - 1), len(ids) - 1}):
        rank = 3 if k == 1 else 1
        chosen = {"id": ids[k], "rank": rank, "logprob": -float(rank)}
        top = [
            chosen if rank == 1 else {"id": 30, "rank": 1, "logprob": -1.0},
            {"id": 31, "rank": 2, "logprob": -2.0},
        ]
        probes.append(
            {"output_offset": k, "row": len(prompt) - 1 + k, "chosen": chosen, "top": top}
        )
    return probes


class Engine:
    def __init__(self, spool: Path, renderer: Renderer) -> None:
        self.spool = spool
        self.renderer = renderer
        self.live: dict[str, Request] = {}
        self.batches: list[list[Request]] = []
        self.events: list[tuple[str, int, int]] = []
        self.peak = 0
        self.slow_row: int | None = None
        self.retired: list[str] = []
        self.count = self.starts = 0
        self.mode = "normal"
        self.retain_rows: set[int] | None = None

    def enqueue(self, batch: list[Request]) -> list[tuple[str, str]]:
        if self.mode == "intent":
            raise OSError("pre-enqueue interruption")
        self.batches.append(batch)
        ids = [str(i) for i in range(self.count, self.count + len(batch))]
        self.live.update(zip(ids, batch, strict=True))
        self.peak = max(self.peak, len(self.live))
        self.events.extend(("enqueue", r.turn.source_row, r.turn.user_ordinal) for r in batch)
        self.count += len(batch)
        if self.mode == "reused" and self.retired:
            return [("internal-" + i, self.retired[0]) for i in ids]
        return [("internal-" + i, i) for i in ids]

    def _cutoff(self, request: Request) -> bool:
        return request.turn.user_content == "Cut off." or (
            self.retain_rows is not None and request.turn.source_row not in self.retain_rows
        )

    def next_completions(self, deadline: float, progress: Callable[[], None]) -> list[Completion]:
        torch = pytest.importorskip("torch")
        writer = pytest.importorskip("safetensors.torch")
        if self.mode == "deadline":
            raise TimeoutError("deliberate decode budget cutoff")
        ready = [key for key, r in self.live.items() if r.turn.source_row != self.slow_row]
        finished = []
        for key in reversed(ready or list(self.live)):
            request = self.live.pop(key)
            self.events.append(("finished", request.turn.source_row, request.turn.user_ordinal))
            prompt = request.prompt.ids
            output = [
                *self.renderer.tokenizer.encode(
                    "plan</think>  Visible answer.  ", add_special_tokens=False
                ).ids,
                154827,
            ]
            if self._cutoff(request):
                finished.append(Completion(key, prompt, [15300] * MAX_OUTPUT, "length", None, None))
                continue
            ids = prompt + output[:-1]
            path = self.spool / f"{key}.safetensors"
            writer.save_file(
                {
                    "hidden_states": torch.full(
                        (len(ids), 3, 4096), int(key) + 1, dtype=torch.bfloat16
                    ),
                    "token_ids": torch.tensor(ids, dtype=torch.int64),
                },
                str(path),
            )
            if self.mode == "oversized":
                with path.open("r+b") as handle:
                    handle.truncate(MAX_CONNECTOR_BYTES + 1)
            external = "unrelated" if self.mode == "wrong" else key
            finished.append(
                Completion(
                    external, prompt, output, "stop", 154827, path, _probe_fixture(prompt, output)
                )
            )
        if self.mode == "late" and self.retired:
            f = finished[0]
            finished[0] = Completion(
                self.retired[0], f.prompt_ids, f.output_ids, f.finish, f.stop, f.connector
            )
        self.retired.extend(f.request_id for f in finished)
        return finished

    def abort(self, internal: list[str]) -> None:
        for i in internal:
            self.live.pop(i.removeprefix("internal-"), None)

    def progress(self) -> Json:
        return {"spool_bytes": sum(p.stat().st_size for p in self.spool.glob("*.safetensors"))}

    def cleanup(self, path: Path) -> None:
        path.unlink()


@dataclass
class Pilot:
    root: Path
    queues_dir: Path
    report_dir: Path
    engine: Engine
    queues: list[q.Queue]

    def run(
        self, shard: int, *, interrupt: int | None = None, commit: Callable[[], None] = _nothing
    ) -> Json:
        return capture.run_calibration_shard(
            queue_path=str(self.queues_dir / f"shard-{shard:02d}.json"),
            output_root=str(self.root),
            weights_path="unused-fake",
            assets_path=str(rb.REFERENCE_ASSETS),
            commit=commit,
            deadline=time.monotonic() + 300,
            interrupt_after=interrupt,
        )

    def read(self) -> Json:
        return rb.readback(self.queues_dir, self.root, self.report_dir)


def _family(renderer: Renderer, shard: int, row: int, texts: list[str]) -> list[Turn]:
    ids: list[int] = renderer.tokenizer.encode(
        renderer.template.render(
            messages=[{"role": "user", "content": texts[0]}],
            tools=None,
            add_generation_prompt=True,
            clear_thinking=False,
            reasoning_effort="max",
        ),
        add_special_tokens=False,
    ).ids
    return [
        Turn(
            sha(f"fixture-{row}".encode()),
            "fixture",
            row,
            i,
            2 * i,
            "stem" if i == 1 else "code",
            "train",
            shard,
            row,
            row,
            row,
            row,
            text,
            sha(text.encode()),
            1000 * row + i,
            None if i else ids,
        )
        for i, text in enumerate(texts)
    ]


@pytest.fixture
def pilot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Pilot:
    for lib in ("tokenizers", "jinja2", "safetensors.torch"):
        pytest.importorskip(lib)
    pytest.importorskip("torch").set_num_threads(1)
    root, inputs = tmp_path / "download", tmp_path / "inputs"
    root.mkdir()
    inputs.mkdir()
    put_json(root / "calibration-run.json", {"capture_id": str(uuid4())})
    renderer = Renderer(rb.REFERENCE_ASSETS)
    families = [
        [
            [
                "First.",
                "What is a proton made of?",
                "Can you expand your last example?",
                "What is the electric charge of down quark?",
            ],
            ["Other."],
        ],
        [["Cut off.", "Depends on cutoff."], ["Last."]],
    ]
    queues = [
        q.Queue(
            f"shard-{s:02d}",
            sha(str(s).encode()),
            [_family(renderer, s, 1000 * s + j, family) for j, family in enumerate(shard)],
        )
        for s, shard in enumerate(families)
    ]
    for queue in queues:
        put_json(inputs / (queue.name + ".json"), {"test": True})
    lookup = {queue.name: queue for queue in queues}
    monkeypatch.setattr(capture, "load_queue", lambda p: lookup[p.stem])
    monkeypatch.setattr(rb, "load_queue", lambda p: lookup[p.stem])
    engine = Engine(tmp_path, renderer)

    @contextmanager
    def open_fake(weights: Path, assets: Path) -> Iterator[Engine]:
        engine.starts += 1
        yield engine

    monkeypatch.setattr(capture, "open_engine", open_fake)
    return Pilot(root, inputs, tmp_path / "report", engine, queues)


def test_two_shards_resume_review_and_verify_original_connectors(pilot: Pilot) -> None:
    first = pilot.run(0, interrupt=1)
    assert first["status"] == "interrupted"
    assert first["accepted_this_invocation"] == 1
    assert [len(b) for b in pilot.engine.batches] == [1]
    assert pilot.engine.events == [("enqueue", 0, 0), ("finished", 0, 0)]
    (marker,) = pilot.root.rglob("accepted.json")
    digest = file_sha(marker)
    assert pilot.run(1)["status"] == "blocked"
    assert pilot.run(0)["status"] == "blocked"
    assert any(len(batch) > 1 for batch in pilot.engine.batches)
    (packet,) = pilot.root.rglob("review-packet.json")
    saved = read_json(packet)
    assert [m["role"] for m in saved["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert saved["messages"][1]["reasoning_content"] == "plan"
    assert saved["messages"][3]["content"] == "  Visible answer.  "
    review_hold(packet, "approve", "human fixture", "The answer supplies the referenced example.")
    assert pilot.run(0)["status"] == "complete"
    started = pilot.engine.starts
    assert pilot.run(0)["accepted_this_invocation"] == 0
    assert started == pilot.engine.starts
    assert digest == file_sha(marker)
    summary = pilot.read()
    assert summary["status"] == "incomplete"
    counts = summary["counts"]
    assert (
        counts["attempted_families"],
        counts["held_families"],
        counts["rejected_turns"],
        counts["rejected_ancestor_turns"],
        counts["retained_replies"],
    ) == (4, 0, 1, 1, 6)
    n = (
        len(
            pilot.engine.renderer.tokenizer.encode(
                "plan</think>  Visible answer.  ", add_special_tokens=False
            ).ids
        )
        + 1
    )
    assert counts["fresh_positions"] == 6 * n
    assert summary["by_domain"]["stem"]["retained_replies"] == 1
    order = read_json_list(pilot.report_dir / "source-order.json")
    assert [x["source_row"] for x in order] == sorted(x["source_row"] for x in order)
    manifest = read_json(pilot.root / "native-capture.json")
    records = manifest["records"]
    assert [r["record_id"] for r in records] == sorted(r["record_id"] for r in records)
    assert all(len(reqs) == 1 for reqs in seeds_by_turn(pilot.engine).values())
    assert pilot.read()["manifest_sha256"] == summary["manifest_sha256"]
    (pilot.root / records[0]["file"]).write_bytes(b"x")
    with pytest.raises(ValueError, match="Invalid acceptance"):
        pilot.read()
    assert read_json(pilot.report_dir / "report.json")["status"] == "invalid"


def read_json_list(path: Path) -> list[Json]:
    return list(json.loads(path.read_bytes()))


def seeds_by_turn(engine: Engine) -> dict[str, list[int]]:
    requests: dict[str, list[int]] = {}
    for batch in engine.batches:
        for r in batch:
            requests.setdefault(r.turn.turn_id, []).append(r.turn.generation_seed)
    return requests


def test_rolling_lanes_refill_around_straggler_and_resume_only_after_commit(
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = pilot.queues[0]
    queue.families[:] = [
        _family(
            pilot.engine.renderer,
            0,
            row,
            ["Opening."] if row != 1 else ["Question.", "What is a proton made of?"],
        )
        for row in range(23)
    ]
    pilot.engine.slow_row = 0
    pilot.engine.retain_rows = {0, 1}
    original = pilot.engine.enqueue
    marker = (
        pilot.root / "shard-00/turns" / queue.families[1][0].turn_id / "attempt-0001/accepted.json"
    )
    committed = []

    def commit() -> None:
        if marker.exists():
            committed.append(file_sha(marker))

    def enqueue(batch: list[Request]) -> list[tuple[str, str]]:
        for r in batch:
            if r.turn.user_ordinal:
                assert committed[-1] == file_sha(marker)
                assert r.prompt.parents == [committed[-1]]
        return original(batch)

    monkeypatch.setattr(pilot.engine, "enqueue", enqueue)
    result = pilot.run(0, commit=commit)
    assert result["status"] == "blocked"
    assert pilot.engine.peak == len(pilot.engine.batches[0]) == 16
    events = pilot.engine.events
    assert [row for event, row, ordinal in events if event == "enqueue" and not ordinal] == list(
        range(23)
    )
    assert (
        events.index(("finished", 1, 0))
        < events.index(("enqueue", 1, 1))
        < events.index(("finished", 0, 0))
    )
    assert events.index(("enqueue", 22, 0)) < events.index(("finished", 0, 0))
    assert sum(map(len, pilot.engine.batches)) == 24
    counts = pilot.read()["counts"]
    assert (counts["retained_replies"], counts["attempted_families"]) == (3, 23)


@pytest.mark.parametrize(
    ("mode", "error"), [("late", "Unknown or repeated"), ("reused", "distinct internal")]
)
def test_retired_external_id_never_credits_a_refilled_lane(
    pilot: Pilot, mode: str, error: str
) -> None:
    queue = pilot.queues[0]
    queue.families[:] = [_family(pilot.engine.renderer, 0, row, ["Opening."]) for row in range(17)]
    pilot.engine.slow_row = 0
    pilot.engine.retain_rows = set()
    pilot.engine.mode = mode
    with pytest.raises(ValueError, match=error):
        pilot.run(0)
    last = pilot.root / "shard-00/turns" / queue.families[-1][0].turn_id / "attempt-0001"
    assert (last / "intent.json").exists()
    assert not (last / "final.json").exists()
    assert not list(pilot.root.rglob("accepted.json"))
    assert pilot.read()["counts"]["length_cutoffs"] == 15


def test_a_valid_external_id_with_another_lanes_prompt_is_not_accepted(
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = pilot.engine.next_completions

    def swapped(deadline: float, progress: Callable[[], None]) -> list[Completion]:
        a, b = original(deadline, progress)
        return [
            Completion(b.request_id, a.prompt_ids, a.output_ids, a.finish, a.stop, a.connector),
            Completion(a.request_id, b.prompt_ids, b.output_ids, b.finish, b.stop, b.connector),
        ]

    monkeypatch.setattr(pilot.engine, "next_completions", swapped)
    with pytest.raises(ValueError, match="Mismatched final request ID or engine prompt"):
        pilot.run(0)
    assert not list(pilot.root.rglob("accepted.json"))


def test_short_write_on_refill_preserves_committed_and_pending_peers(
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = pilot.queues[0]
    queue.families[:] = [
        _family(pilot.engine.renderer, 0, n, [f"Question {n}."]) for n in range(17)
    ]
    pilot.engine.slow_row = 0
    pilot.engine.retain_rows = {1, 16}
    last = queue.families[-1][0]
    first = queue.families[1][0]
    marker = pilot.root / "shard-00/turns" / first.turn_id / "attempt-0001/accepted.json"

    def crash(source: Path, dest: Path, deadline: float) -> None:
        if dest.parent.name == last.turn_id:
            (dest / "connector.partial").write_bytes(source.read_bytes()[:17])
            raise OSError("refill short write")
        copy_connector(source, dest, deadline)

    with monkeypatch.context() as m:
        m.setattr(capture, "copy_connector", crash)
        with pytest.raises(OSError, match="refill short write"):
            pilot.run(0)
    digest = file_sha(marker)
    assert ("finished", 0, 0) not in pilot.engine.events
    assert pilot.run(0)["status"] == "blocked"
    seeds = seeds_by_turn(pilot.engine)
    assert seeds[first.turn_id] == [first.generation_seed]
    assert seeds[last.turn_id] == [last.generation_seed, last.generation_seed]
    assert file_sha(marker) == digest
    assert [p.stat().st_size for p in pilot.root.rglob("connector.partial")] == [17]
    counts = pilot.read()["counts"]
    assert (
        counts["attempted_families"],
        counts["retained_replies"],
        counts["unknown_outcome_attempts"],
        counts["partial_attempts"],
    ) == (17, 2, 1, 1)


@pytest.mark.parametrize("point", ["short_copy", "full_copy", "before_marker", "after_marker"])
def test_recovery_on_both_sides_of_acceptance(
    point: str, pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    def partial(source: Path, dest: Path, deadline: float) -> None:
        if point == "short_copy":
            (dest / "connector.partial").write_bytes(source.read_bytes()[:17])
        else:
            copy_connector(source, dest, deadline)
        raise OSError("interrupted write")

    def interrupt_commit() -> None:
        if any(
            pilot.root.rglob(
                "accepted.json" if point == "after_marker" else "connector.safetensors"
            )
        ):
            raise OSError("interrupted commit")

    with monkeypatch.context() as m:
        if point in {"short_copy", "full_copy"}:
            m.setattr(capture, "copy_connector", partial)
            callback = _nothing
        else:
            callback = interrupt_commit
        with pytest.raises(OSError, match="interrupted"):
            pilot.run(0, interrupt=1, commit=callback)
    assert pilot.run(0)["status"] == "blocked"
    opener = pilot.queues[0].families[0][0]
    seeds = seeds_by_turn(pilot.engine)[opener.turn_id]
    assert seeds == [opener.generation_seed] * (2 if point == "short_copy" else 1)
    assert sum(1 for _ in pilot.root.rglob("connector.partial")) == (point == "short_copy")
    assert pilot.read()["counts"]["retained_replies"] == 3


def test_enqueued_budget_cutoff_and_intent_only_have_different_denominators(pilot: Pilot) -> None:
    pilot.engine.mode = "intent"
    with pytest.raises(OSError, match="pre-enqueue"):
        pilot.run(0)
    assert pilot.read()["counts"]["unattempted_families"] == 4
    pilot.engine.mode = "deadline"
    assert pilot.run(0)["status"] == "deadline"
    summary = pilot.read()
    assert summary["counts"]["attempted_families"] == summary["counts"]["budget_cutoff_turns"] == 2
    assert summary["manifest_sha256"] is None


def test_request_mismatch_and_foreign_capture_fail(pilot: Pilot) -> None:
    pilot.engine.mode = "wrong"
    with pytest.raises(ValueError, match="Unknown or repeated"):
        pilot.run(1)
    assert not list(pilot.root.rglob("accepted.json"))
    put_json(pilot.root / "calibration-run.json", {"capture_id": str(uuid4())}, replace=True)
    with pytest.raises(ValueError, match="Mixed shard"):
        pilot.read()
    shutil.copytree(pilot.root / "shard-01", pilot.root / "foreign-copy")
    with pytest.raises(ValueError, match="Unexpected entry"):
        pilot.read()


@pytest.mark.parametrize("corruption", ["duplicate_attempt", "wrong_seed", "recipe", "history"])
def test_reader_rejects_forged_source_or_repeated_acceptance(pilot: Pilot, corruption: str) -> None:
    assert pilot.run(0)["status"] == "blocked"
    turn = pilot.queues[0].families[0][1]
    directory = pilot.root / "shard-00/turns" / turn.turn_id / "attempt-0001"
    if corruption == "duplicate_attempt":
        shutil.copytree(directory, directory.with_name("attempt-0002"))
        expected = "Repeated delivery"
    elif corruption == "recipe":
        recipe = pilot.root / "shard-00/recipe.json"
        put_json(recipe, {**read_json(recipe), "clear_thinking": True}, replace=True)
        expected = "Mixed shard capture or recipe"
    else:
        intent = directory / "intent.json"
        fields: Json = (
            {"generation_seed": turn.generation_seed + 1}
            if corruption == "wrong_seed"
            else {"parent_markers": []}
        )
        put_json(intent, {**read_json(intent), **fields}, replace=True)
        expected = "Intent source, recipe or history"
    with pytest.raises(ValueError, match=expected):
        pilot.read()
    assert not (pilot.root / "native-capture.json").exists()


def test_sparse_orphan_counts_before_copy_and_preserves_the_paid_prefix(pilot: Pilot) -> None:
    assert pilot.run(0, interrupt=1)["status"] == "interrupted"
    (marker,) = pilot.root.rglob("accepted.json")
    original = file_sha(marker)
    shard = pilot.root / "shard-00"
    orphan = (
        shard / "turns" / pilot.queues[0].families[1][0].turn_id / "attempt-0001/connector.partial"
    )
    orphan.parent.mkdir(parents=True)
    fill = MAX_SHARD_BYTES - HOST_RESERVE_BYTES - 2**20 - 150_000 - logical_bytes(shard)
    with orphan.open("xb") as handle:
        handle.truncate(fill)
    result = pilot.run(0)
    assert result["status"] == "storage_limit"
    assert result["accepted_this_invocation"] == 0
    assert result["observed_committed_turns"] == 1
    cutoffs = list(shard.rglob("storage.json"))
    assert len(cutoffs) == 2
    for cutoff in cutoffs:
        assert read_json(cutoff)["connector_bytes"] > 150_000
        assert not (cutoff.parent / "connector.partial").exists()
    assert logical_bytes(shard) < MAX_SHARD_BYTES - HOST_RESERVE_BYTES
    started = pilot.engine.starts
    assert pilot.run(0)["status"] == "storage_limit"
    assert pilot.engine.starts == started
    assert orphan.stat().st_size == fill
    assert file_sha(marker) == original
    counts = pilot.read()["counts"]
    assert counts["storage_blocked_attempts"] == 2
    assert counts["retained_replies"] == 1
    assert counts["orphan_partial_attempts"] == 1
    assert counts["downloaded_shard_bytes"] >= fill


def test_oversized_single_connector_rejected_before_copy(pilot: Pilot) -> None:
    pilot.engine.mode = "oversized"
    with pytest.raises(ValueError, match="Connector exceeds"):
        pilot.run(0, interrupt=1)
    assert not list(pilot.root.rglob("connector.partial"))
    assert not list(pilot.root.rglob("connector.safetensors"))
    assert MAX_CONNECTOR_BYTES == (40960 - 1) * 24584 + 4096


@pytest.mark.parametrize(
    "damage",
    [
        "lost_marker_and_tensor",
        "forged_count",
        "different_event",
        "wrong_observed",
        "wrong_publisher",
    ],
)
def test_receipt_damage_blocks_readback_and_reenqueue(pilot: Pilot, damage: str) -> None:
    end = pilot.run(0, interrupt=1)
    shard = pilot.root / "shard-00"
    (marker,) = shard.rglob("accepted.json")
    event = {
        "attempt": marker.parent.relative_to(shard).as_posix(),
        "turn_id": marker.parent.parent.name,
        "marker_sha256": file_sha(marker),
    }
    assert end["accepted_events"] == end["observed_committed_events"] == [event]
    assert end["recovered_events"] == []
    assert read_json(marker)["accepted_by_invocation"] == end["invocation_id"]
    if damage == "lost_marker_and_tensor":
        marker.unlink()
        marker.with_name("connector.safetensors").unlink()
    elif damage == "wrong_publisher":
        put_json(
            marker, {**read_json(marker), "accepted_by_invocation": str(uuid4())}, replace=True
        )
    else:
        if damage == "different_event":
            end["accepted_events"][0]["attempt"] = "turns/foreign/attempt-0002"
        elif damage == "wrong_observed":
            end["observed_committed_turns"] = 2
        else:
            end["accepted_this_invocation"] = 999
        put_json(shard / "invocations" / end["invocation_id"] / "end.json", end, replace=True)
    calls = len(pilot.engine.batches)
    with pytest.raises(ValueError, match="End receipt"):
        pilot.run(0)
    with pytest.raises(ValueError, match="End receipt"):
        pilot.read()
    assert len(pilot.engine.batches) == calls
    assert read_json(pilot.report_dir / "report.json")["status"] == "invalid"


@pytest.mark.parametrize("crash", [False, True])
def test_exact_copy_boundary_can_publish_or_recover_marker_inside_reserve(
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
    crash: bool,
) -> None:
    shard = pilot.root / "shard-00"
    sizes = []

    def last_copy(source: Path, dest: Path, deadline: float) -> None:
        size = source.stat().st_size
        pad = shard / ".writing-existing"
        with pad.open("xb") as sparse:
            sparse.truncate(
                MAX_SHARD_BYTES - 2 * HOST_RESERVE_BYTES - logical_bytes(shard) - size - 1
            )
        assert pad.stat().st_blocks == 0
        copy_connector(source, dest, deadline)
        sizes.append(size)
        assert MAX_SHARD_BYTES - logical_bytes(shard) == 2 * HOST_RESERVE_BYTES + 1
        if crash:
            raise OSError("after entire recoverable copy")

    with monkeypatch.context() as m:
        m.setattr(capture, "copy_connector", last_copy)
        if crash:
            with pytest.raises(OSError, match="recoverable copy"):
                pilot.run(0, interrupt=1)
        else:
            end = pilot.run(0, interrupt=1)
    if crash:
        end = pilot.run(0, interrupt=1)
        assert end["status"] == "storage_limit"
        assert end["accepted_this_invocation"] == 0
        assert end["recovered_events"] == end["observed_committed_events"]
    else:
        assert end["status"] == "interrupted"
        assert end["observed_peak_spool_bytes"] >= sizes[0]
        assert end["accepted_events"] == end["observed_committed_events"]
    assert end["durable_end"] is True
    assert len(pilot.engine.batches) == 1
    assert end["observed_committed_turns"] == 1
    (marker,) = shard.rglob("accepted.json")
    assert file_sha(marker) == end["observed_committed_events"][0]["marker_sha256"]
    assert read_json(marker)["accepted_by_invocation"] == end["invocation_id"]
    free = MAX_SHARD_BYTES - logical_bytes(shard)
    assert HOST_RESERVE_BYTES < free < 2 * HOST_RESERVE_BYTES
    assert pilot.read()["counts"]["retained_replies"] == 1


def test_large_length_receipt_uses_reserved_space_and_permanently_stops_enqueues(
    pilot: Pilot,
) -> None:
    queue = pilot.queues[1]
    shard = pilot.root / queue.name
    turn = queue.families[0][0]
    orphan = shard / "turns" / turn.turn_id / "attempt-0001/connector.partial"
    orphan.parent.mkdir(parents=True)
    (shard / "invocations").mkdir()
    put_json(shard / "owner.json", shard_owner(pilot.root, queue))
    put_json(shard / "recipe.json", capture_recipe())
    with orphan.open("xb") as sparse:
        sparse.truncate(MAX_SHARD_BYTES - 2 * HOST_RESERVE_BYTES - 70_000 - logical_bytes(shard))
    first = pilot.run(1, interrupt=1)
    assert first["durable_end"] is True
    anchor = read_json(shard / "storage-stop.json")
    files_before = logical_bytes(shard)
    again = pilot.run(1, interrupt=1)
    assert again["status"] == first["status"] == "storage_limit"
    assert again["storage_stop_invocation"] == anchor["invocation_id"] == first["invocation_id"]
    assert logical_bytes(shard) == files_before < MAX_SHARD_BYTES - HOST_RESERVE_BYTES
    assert pilot.engine.starts == len(pilot.engine.batches) == 1
    (final,) = shard.rglob("final.json")
    result = read_json(final)
    assert result["finish_reason"] == "length"
    assert result["output_token_ids"] == [15300] * MAX_OUTPUT
    counts = pilot.read()["counts"]
    assert (
        counts["durable_storage_stops"]
        == counts["length_cutoffs"]
        == counts["acknowledged_enqueues"]
        == 1
    )
    assert counts["budget_cutoff_attempts"] == counts["retained_replies"] == 0
    assert final.stat().st_size > 190_000


@pytest.mark.parametrize(("ids", "stop"), [([154827], 154827), ([101], None), ([154827], None)])
def test_reader_refuses_impossible_length_even_without_retained_tensors(
    pilot: Pilot,
    ids: list[int],
    stop: int | None,
) -> None:
    pilot.run(1)
    shard = pilot.root / "shard-01"
    (final,) = (
        path for path in shard.rglob("final.json") if read_json(path)["finish_reason"] == "length"
    )
    receipt = read_json(final)
    assert len(receipt["output_token_ids"]) == MAX_OUTPUT
    put_json(final, {**receipt, "output_token_ids": ids, "stop_reason": stop}, replace=True)
    with pytest.raises(ValueError, match=r"stop|Length"):
        pilot.read()
    assert read_json(pilot.report_dir / "report.json")["status"] == "invalid"


def test_engine_abort_and_error_are_not_deadlines_or_length_cutoffs(
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def abort_and_error(deadline: float, progress: Callable[[], None]) -> list[Completion]:
        return [
            Completion(key, req.prompt.ids, [], finish, None, None)
            for (key, req), finish in zip(
                pilot.engine.live.items(), ("abort", "error"), strict=True
            )
        ]

    monkeypatch.setattr(pilot.engine, "next_completions", abort_and_error)
    assert pilot.run(1)["status"] == "blocked"
    counts = pilot.read()["counts"]
    assert counts["engine_aborts"] == counts["engine_errors"] == 1
    assert (
        counts["length_cutoffs"]
        == counts["budget_cutoff_attempts"]
        == counts["retained_replies"]
        == 0
    )


def test_bounds_use_verified_pilot_credit_drain_crossing_and_resume_at_a_whole_family() -> None:
    recovered = [
        FamilyBalance("pilot", 999_800, 0, started=True),
        FamilyBalance("active", 75, 2, started=True),
        FamilyBalance("next", 0, 1, started=False),
    ]
    assert next_families(recovered, 4, 1_000_000) == ["active"]
    recovered[1] = FamilyBalance("active", 220, 1, started=True)
    assert next_families(recovered, 4, 1_000_000) == ["active"]
    recovered[1] = FamilyBalance("active", 285, 0, started=True)
    assert next_families(recovered, 4, 1_000_000) == []
    assert sum(f.retained_positions for f in recovered) == 1_000_085


def test_refill_reserves_all_live_family_turns_before_opening_the_next_family() -> None:
    balances = [
        FamilyBalance("pilot", 960_000, 0, started=True),
        FamilyBalance("slow", 0, 2, started=False),
        FamilyBalance("short", 0, 1, started=False),
        FamilyBalance("later", 0, 1, started=False),
    ]
    assert next_families(balances, 16, 1_000_000) == ["slow"]
    assert next_families(balances, 16, 1_000_000, in_flight=frozenset({"slow"})) == []
    balances[1] = FamilyBalance("slow", 10_000, 1, started=True)
    assert next_families(balances, 16, 1_000_000) == ["slow"]
    balances[1] = FamilyBalance("slow", 42_768, 0, started=True)
    assert next_families(balances, 16, 1_000_000) == []


def test_actual_frozen_200_mixed_native_files_199_shortfall_and_wave_credit(
    pilot: Pilot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_name = os.environ.get("GLM_CALIBRATION_BATCH")
    if not batch_name:
        pytest.skip("Set GLM_CALIBRATION_BATCH to the local sealed batch-001 release.")
    pytest.importorskip("duckdb")
    batch = Path(batch_name)
    inputs = tmp_path / "actual-queues"
    q.stage_queues(batch, inputs)
    pilot.queues_dir = inputs
    pilot.queues = [q.load_queue(inputs / f"{name}.json") for name in ("shard-00", "shard-01")]
    monkeypatch.setattr(capture, "load_queue", q.load_queue)
    monkeypatch.setattr(rb, "load_queue", q.load_queue)
    left, right = pilot.queues
    longest = max(left.turns, key=lambda t: len(t.offline_opening_ids or []))
    pilot.engine.retain_rows = {
        left.turns[0].source_row,
        longest.source_row,
        1183515,
        right.families[98][0].source_row,
    }
    assert sum(map(len, left.families)) == 128
    assert sum(map(len, right.families)) == 118
    assert pilot.run(0, interrupt=1)["status"] == "interrupted"
    assert pilot.run(0)["status"] == "blocked"
    assert pilot.run(1, interrupt=1)["status"] == "interrupted"
    snapshot = tmp_path / "download-199"
    shutil.copytree(pilot.root, snapshot)
    partial = rb.readback(inputs, snapshot, tmp_path / "read-199")
    assert partial["counts"]["attempted_families"] == 199
    assert not partial["calibration_complete"]
    assert pilot.run(1)["status"] == "blocked"
    result = pilot.read()
    assert result["counts"]["attempted_families"] == 200
    assert result["calibration_complete"]
    assert result["counts"]["held_turns"] >= 1
    assert result["counts"]["held_ancestor_turns"] >= 1
    assert len(seeds_by_turn(pilot.engine)) == result["counts"]["acknowledged_enqueues"]
    assert any(
        r["prompt_len"] == 4317 for r in read_json(pilot.root / "native-capture.json")["records"]
    )
    order = read_json_list(pilot.report_dir / "source-order.json")
    assert len(order) == 246
    assert sum(r["state"] == "committed" for r in order if r["source_row"] == 1183515) == 3
    plan = stage_wave_plan(batch, tmp_path / "wave", pilot_queues=inputs, pilot_download=pilot.root)
    assert plan["dispatch_authorized"] is False
    assert plan["families"] == 4800
    assert sum(plan["shard_credits"].values()) == result["counts"]["fresh_positions"]
    assert set(plan["shard_credits"].values()) != {0}
    with pytest.raises(ValueError, match="Not a pilot shard"):
        q.load_queue(tmp_path / "wave/plan-shard-02.json")
