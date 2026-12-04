"""Read the real V2 origin; write all synthetic tail output to an isolated test directory."""

from __future__ import annotations

import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from test_calibration_capture import Engine

from gpu.modal_workers import calibration_tail as tail
from gpu.modal_workers.calibration_contract import SHARD_NAMES, Json, file_sha, put_json, read_json
from gpu.modal_workers.calibration_history import Renderer
from gpu.modal_workers.calibration_queue import load_queue
from gpu.modal_workers.calibration_readback import REFERENCE_ASSETS
from gpu.modal_workers.continuation_audit import _check_costs, _closeout, audit_continuation
from gpu.modal_workers.continuation_evidence import (
    EXTERNAL,
    SOURCE_MANIFEST,
    TASK_RETURNS,
    _confirm_tasks,
)
from gpu.modal_workers.continuation_plan import (
    NO_RETRY,
    RECEIPT,
    RETRY_ALL,
    load_shard_plan,
    shard_work,
    stage_continuation,
)
from gpu.modal_workers.native_wave_imports import PilotShard

if TYPE_CHECKING:
    from collections.abc import Iterator

    from gpu.modal_workers.calibration_engine import Request
    from gpu.modal_workers.calibration_queue import Queue


@pytest.fixture(scope="module")
def evidence(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path, str]:
    return stopped_v2_plan(tmp_path_factory.mktemp("fixture-inputs") / "plan")


def stopped_v2_plan(plan: Path) -> tuple[Path, Path, Path, str]:
    if not (os.environ.get("GLM_STOPPED_V2") and os.environ.get("GLM_PILOT_QUEUES")):
        pytest.skip("Set GLM_STOPPED_V2 and GLM_PILOT_QUEUES to the local quiescent snapshot.")
    for lib in ("tokenizers", "jinja2", "safetensors.torch"):
        pytest.importorskip(lib)
    pytest.importorskip("torch").set_num_threads(2)
    source = Path(os.environ["GLM_STOPPED_V2"]).resolve(strict=True)
    queues = Path(os.environ["GLM_PILOT_QUEUES"]).resolve(strict=True)
    digest = stage_continuation(
        source,
        queues,
        plan,
        policy=RETRY_ALL,
        tasks=source / "readback-recovery/provider-terminal-inputs.json",
        tasks_sha256=TASK_RETURNS,
    )
    return source, queues, plan, digest


def test_actual_membership_and_no_retry_alternative(evidence: tuple[Path, Path, Path, str]) -> None:
    source, queues, plan, digest = evidence
    for index, name in enumerate(SHARD_NAMES):
        queue = load_queue(queues / (name + ".json"))
        info, _ = load_shard_plan(plan, digest, queue)
        body = read_json(plan / (name + ".json"))
        assert info["source_manifest_sha256"] == SOURCE_MANIFEST
        assert [r["turn_id"] for r in body["dispositions"]] == [t.turn_id for t in queue.turns]
        assert len(body["next_turns"]) == (46, 65)[index]
        retries = {r["turn_id"] for r in body["dispositions"] if r["decision"] == EXTERNAL}
        assert len(retries) == 16
        assert retries <= set(body["next_turns"])
        committed = {r["turn_id"] for r in body["dispositions"] if r["source_state"] == "committed"}
        assert committed.isdisjoint(body["next_turns"])
        safe = shard_work(queue, PilotShard(**body["source"]), body["dispositions"], NO_RETRY, {})
        eligible = {
            f.turns[f.next_ordinal].turn_id for f in safe.families if f.next_ordinal is not None
        }
        assert len(eligible) == (30, 49)[index]
        assert eligible.isdisjoint(retries)
        _assert_unknown_intent_held(queue, body)
    assert (
        file_sha(source / "download/capture/calibration-run.json")
        == read_json(source / "control/volume.json")["identity_sha256"]
    )


def _assert_unknown_intent_held(queue: Queue, body: Json) -> None:
    row = next(r for r in body["dispositions"] if r["source_state"] == "pending")
    row.update(source_state="intent_only", decision="review_ambiguous_origin")
    body["source"]["outcomes"][row["turn_id"]].update(
        state="intent_only", attempts=[{"state": "intent_only"}]
    )
    work = shard_work(queue, PilotShard(**body["source"]), body["dispositions"], RETRY_ALL, {})
    assert row["turn_id"] not in [
        f.turns[f.next_ordinal].turn_id for f in work.families if f.next_ordinal is not None
    ]


def _assert_submissions(queue: Queue, prior: Path, body: Json, submitted: list[Request]) -> None:
    original = {t.turn_id: t for t in queue.turns}
    by_id = {r.turn.turn_id: r for r in submitted}
    assert len(submitted) == len(by_id)
    assert all(original[r.turn.turn_id] == r.turn for r in submitted)
    for item in body["dispositions"]:
        if item["source_state"] == "committed":
            assert item["turn_id"] not in by_id
        if item["decision"] == EXTERNAL:
            req = by_id[item["turn_id"]]
            old = read_json(prior / item["external_origin"]["attempt"] / "intent.json")
            assert old["generation_seed"] == req.turn.generation_seed
            assert old["prompt_token_ids"] == req.prompt.ids


def test_untrusted_task_return_cannot_enable_a_retry(tmp_path: Path) -> None:
    path = tmp_path / "edited.json"
    put_json(path, {"events": []})
    with pytest.raises(ValueError, match="reviewed V2 snapshot"):
        _confirm_tasks(path, file_sha(path), {}, {})


def test_no_authority_no_call_and_no_one_worker_closeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PILOT_TAIL_AUTHORITY_SHA256", raising=False)
    with pytest.raises(ValueError, match="authority"):
        tail.run_tail_shard(
            queue_path="",
            plan_path="",
            prior_capture_root="",
            output_root="",
            weights_path="",
            assets_path="",
            commit=lambda: None,
            deadline=time.monotonic() + 30,
        )
    close = tmp_path / "close.json"
    put_json(
        close,
        {
            "plan_sha256": "plan",
            "capture_id": "uuid",
            "volume_id": "vo-local",
            "calls": {"shard-00": {}},
        },
    )
    with pytest.raises(ValueError, match="Wrong tail closeout"):
        _closeout(close, file_sha(close), "plan", "uuid")


def test_charges_include_zero_yield_segments_and_the_cpu_probe() -> None:
    objects = {k: {"ap-" + k} for k in ("v1", "v2", "cpu", "tail")}
    rows = [{"object_id": "ap-" + k, "cost": "1.25"} for k in objects]
    statement = {
        "paid_by_scope_and_category_usd": {k: {"compute": "1.25"} for k in objects},
        "combined_published_pilot_usd": "5.00",
    }
    assert _check_costs(statement, {"billing_rows": rows}, objects) == dict.fromkeys(
        objects, "1.25"
    )
    with pytest.raises(ValueError, match="Scope missing"):
        _check_costs(statement, {"billing_rows": rows[1:]}, objects)


def test_no_enqueue_if_lazy_engine_start_consumes_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import ExitStack  # noqa: PLC0415
    from unittest.mock import Mock  # noqa: PLC0415

    clock = [1.0]
    engine = Mock()

    @contextmanager
    def late_engine() -> Iterator[Mock]:
        clock[0] = 3.0
        yield engine

    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    with ExitStack() as stack:
        lazy = tail._LazyEngine(late_engine, stack, 2.0)
        with pytest.raises(TimeoutError, match="deadline"):
            lazy.enqueue([])
    engine.enqueue.assert_not_called()


def mock_tail_returns(
    evidence: tuple[Path, Path, Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    retain_rows: set[int] | None = None,
) -> tuple[Path, Path, Json]:
    source, queues, original, digest = evidence
    inputs = tmp_path / "inputs"
    shutil.copytree(original, inputs)
    download = tmp_path / "isolated-test-tail"
    root = download / "capture"
    root.mkdir(parents=True)
    uid = str(uuid4())
    put_json(root / "calibration-run.json", {"capture_id": uid})
    prior = source / "download/capture"
    identity = read_json(prior / "calibration-run.json")["capture_id"]
    volume = read_json(source / "control/volume.json")["id"]
    now = time.time()
    auth = {
        "decision": "authorize-separate-two-shard-continuation",
        "shards": list(SHARD_NAMES),
        "policy": RETRY_ALL,
        "plan_sha256": digest,
        "capture_id": uid,
        "source_capture_id": identity,
        "source_volume_id": volume,
        "output_volume_id": "vo-local-fixture",
        "ten_worker_authorized": False,
        "task_returns_sha256": TASK_RETURNS,
        "approved_by": "isolated-test-fixture",
        "approval_ref": "local mock only",
        "reservation_id": "fixture-no-money",
        "reserved_usd": "0.01",
        "issued_unix": now - 5,
        "expires_unix": now + 600,
    }
    put_json(inputs / "authority.json", auth)
    monkeypatch.setenv("PILOT_TAIL_AUTHORITY_SHA256", file_sha(inputs / "authority.json"))
    spool = tmp_path / "spool"
    spool.mkdir()
    engine = Engine(spool, Renderer(REFERENCE_ASSETS))
    engine.retain_rows = {1116274, 722314} if retain_rows is None else retain_rows

    @contextmanager
    def never_remote(*_args: object) -> Iterator[Engine]:
        engine.starts += 1
        yield engine

    monkeypatch.setattr(tail, "open_engine", never_remote)

    def write(name: str) -> Json:
        return tail.run_tail_shard(
            queue_path=str(queues / (name + ".json")),
            plan_path=str(inputs / RECEIPT),
            prior_capture_root=str(prior),
            output_root=str(root),
            weights_path="unused-fake-engine",
            assets_path=str(REFERENCE_ASSETS),
            commit=lambda: None,
            deadline=time.monotonic() + 300,
        )

    close: Json = {
        "capture_id": uid,
        "volume_id": "vo-local-fixture",
        "plan_sha256": digest,
        "calls": {},
        "stopped_apps": {
            "ap-local-fixture": {"app_id": "ap-local-fixture", "state": "stopped", "tasks": "0"}
        },
    }
    for name in SHARD_NAMES:
        queue = load_queue(queues / (name + ".json"))
        n = len(engine.batches)
        res = write(name)
        assert res["status"] in ("complete", "blocked")
        submitted = [r for batch in engine.batches[n:] for r in batch]
        _assert_submissions(queue, prior, read_json(inputs / (name + ".json")), submitted)
        assert write(name)["status"] == "existing_invocation_no_automatic_retry"
        own = download / "leases" / name
        own.mkdir(parents=True)
        lease = {
            "slot": name,
            "output_volume_id": close["volume_id"],
            "source_volume_id": volume,
            "authority_sha256": file_sha(inputs / "authority.json"),
            "capture_id": uid,
            "app_id": "ap-local-fixture",
            "call_id": "fc-fixture-" + name,
            "lease_id": str(uuid4()),
            "input_id": "in-fixture-" + name,
            "plan_sha256": digest,
            "queue_sha256": queue.sha256,
            "code_sha256": "fixture",
        }
        put_json(own / "started.json", lease)
        put_json(
            own / "returned.json", {**lease, "started": now, "finished": time.time(), "result": res}
        )
        close["calls"][name] = {**lease, "return_sha256": file_sha(own / "returned.json")}
    assert engine.starts == 2
    return inputs, download, close


def test_two_mock_tail_returns_include_all_32_reissues_and_cross_origin_readback(
    evidence: tuple[Path, Path, Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, queues, _, digest = evidence
    inputs, download, close = mock_tail_returns(evidence, tmp_path, monkeypatch)
    proof = tmp_path / "closeout.json"
    put_json(proof, close)
    report = audit_continuation(
        source,
        queues,
        inputs / RECEIPT,
        digest,
        download,
        tmp_path / "report",
        closeout_path=proof,
        closeout_sha256=file_sha(proof),
    )
    assert report["issues"] == ["Financial reconciliation is missing or unsettled"]
    assert report["qualification"] == "partial"
    assert [r["attempted_families"] for r in report["shards"].values()] == [100, 100]
    assert [r["reissued_external_cutoffs"] for r in report["shards"].values()] == [16, 16]
    assert report["retained_replies"] >= 93
    assert set(report["original_long_rows_retained"]) == {1116274, 722314}
    assert report["compatible_successors"]
    assert (
        report["controlled_marker_sha256"]
        == read_json(source / "control/before-resume-list.json")["marker_sha256"]
    )
