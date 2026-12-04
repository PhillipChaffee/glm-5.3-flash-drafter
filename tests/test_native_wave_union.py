"""Exercise the actual stopped V2 journals plus a separate, entirely local fixture tail."""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from test_calibration_capture import Engine
from test_disconnect_continuation import mock_tail_returns, stopped_v2_plan
from test_native_wave_inputs import _assert_frozen_sources
from test_native_wave_writer import write

from glm_flash_drafter.features import CANONICAL_ARMS
from gpu.modal_workers import native_wave_union
from gpu.modal_workers.calibration_contract import SHARD_NAMES, Json, file_sha, put_json, read_json
from gpu.modal_workers.calibration_history import Renderer
from gpu.modal_workers.calibration_readback import REFERENCE_ASSETS
from gpu.modal_workers.continuation_audit import audit_continuation
from gpu.modal_workers.continuation_evidence import SOURCE_MANIFEST
from gpu.modal_workers.continuation_plan import RETRY_ALL, SCHEMA
from gpu.modal_workers.native_capture import NativeCaptureReader
from gpu.modal_workers.native_wave_inputs import TRAIN_SHARDS, load_wave_shard
from gpu.modal_workers.native_wave_journal import WaveOrigin, WaveRun, open_journal, replay_journal
from gpu.modal_workers.native_wave_merge import merge_wave_capture
from gpu.modal_workers.native_wave_union import (
    APPROVED_PLAN,
    UnionEvidence,
    main,
    stage_union_wave_inputs,
    verified_step5_quote,
    verify_staged_union,
)

if TYPE_CHECKING:
    from gpu.modal_workers.native_wave_inputs import WaveShard

FIXTURE_AUTHORITY = ("isolated-test-fixture", "local mock only")


def fixture_finance(directory: Path, source: Path, close: Json) -> tuple[Path, Path]:
    """Keep simulated tail settlement and provider rows in the test's private namespace."""
    directory.mkdir()
    scopes = {
        "v1": read_json(source.parent / "glm53-batch001-calibration/pilot-billing-settled.json")[
            "app_ids"
        ],
        "v2": read_json(source / "pilot-billing-latest.json")["app_ids"],
        "cpu": [read_json(source / "read-only-target-probe/billing.json")["app"]],
        "tail": list(close["stopped_apps"]),
    }
    rows = [{"object_id": k, "cost": "1.00"} for apps in scopes.values() for k in apps]
    export = directory / "fixture-provider.json"
    put_json(
        export,
        {
            "fixture_only": True,
            "source": "modal-billing-report",
            "as_of_utc": "fixture",
            "billing_rows": rows,
        },
    )
    finance = directory / "fixture-settled.json"
    put_json(
        finance,
        {
            "fixture_only": True,
            "mode": "settle",
            "run_id": "batch001-first200-native-tail-v1",
            "ten_worker_authorized": False,
            "source_as_of_utc": "fixture",
            "paid_by_scope_and_category_usd": {
                k: {"compute": str(len(v))} for k, v in scopes.items()
            },
            "combined_published_pilot_usd": str(len(rows)),
            "tail_envelope_usd": "1",
            "shared_liabilities_usd": str(len(rows)),
            "cumulative_liabilities_usd": str(len(rows)),
            "within_caps": True,
            "pending": [],
        },
    )
    closeout = directory / "fixture-closeout.json"
    put_json(
        closeout, {**close, "billing_export": {"path": export.name, "sha256": file_sha(export)}}
    )
    return closeout, finance


@dataclass(frozen=True)
class Specimen:
    batch: Path
    evidence: UnionEvidence
    batch_state_hash: str


@pytest.fixture(scope="module")
def specimen(tmp_path_factory: pytest.TempPathFactory) -> Specimen:
    if not os.environ.get("GLM_CALIBRATION_BATCH"):
        pytest.skip("Set GLM_CALIBRATION_BATCH, GLM_STOPPED_V2 and GLM_PILOT_QUEUES.")
    work = tmp_path_factory.mktemp("isolated-calibration")
    batch = Path(os.environ["GLM_CALIBRATION_BATCH"]).resolve(strict=True)
    batch_state = file_sha(batch / "run-state.json")
    old = stopped_v2_plan(work / "plan")
    source, queues, _, digest = old
    assert digest == APPROVED_PLAN
    with pytest.MonkeyPatch.context() as patch:
        plan, download, close = mock_tail_returns(
            old, work, patch, retain_rows={1116274, 722314, 1183515}
        )
    closeout, finance = fixture_finance(work / "mock-billing", source, close)
    audit = work / "fixture-audit"
    report = audit_continuation(
        source,
        queues,
        plan / "wave-inputs.json",
        digest,
        download,
        audit,
        closeout_path=closeout,
        closeout_sha256=file_sha(closeout),
        finance_path=finance,
        finance_sha256=file_sha(finance),
    )
    assert report["qualification"] == "qualified"
    return Specimen(
        batch,
        UnionEvidence(
            source,
            queues,
            plan / "wave-inputs.json",
            file_sha(plan / "authority.json"),
            download,
            audit,
            file_sha(audit / "report.json"),
            closeout,
            file_sha(closeout),
            finance,
            file_sha(finance),
        ),
        batch_state,
    )


@pytest.fixture(scope="module")
def inputs(specimen: Specimen, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    output = tmp_path_factory.mktemp("wave-preparation") / "fixture-inputs"
    evidence = specimen.evidence
    argv = ["stage", str(specimen.batch), str(output)]
    for key, value in asdict(evidence).items():
        argv.extend(("--" + key.replace("_", "-"), str(value)))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", ["native_wave_union", *argv])
        patch.setattr(native_wave_union, "APPROVED_TAIL", FIXTURE_AUTHORITY)
        main()
    assert file_sha(specimen.batch / "run-state.json") == specimen.batch_state_hash
    assert {p.name for p in output.iterdir()} == {
        "wave-inputs.json",
        *(f"wave-{name}.json" for name in TRAIN_SHARDS),
    }
    return output, file_sha(output / "wave-inputs.json")


def _assert_consumed(shard: WaveShard, index: int, ids: dict[str, str]) -> None:
    assert shard.pilot is not None
    assert shard.tail is not None
    assert shard.pilot.counts["attempted_families"] == (70, 51)[index]
    assert shard.pilot.counts["retained_replies"] == (56, 35)[index]
    before = shard.families[:100]
    assert all(f.next_input() is None and f.balance.started for f in before)
    assert any(f.balance.retained_positions == 0 and f.state == "rejected" for f in before)
    held = {r["turn_id"] for r in shard.pilot.outcomes.values() if r["state"] == "held"}
    for f in before:
        if held.intersection(t.turn_id for t in f.turns):
            assert f.state == "held"
            assert f.reason
    assert {s.owner["capture_id"] for s in shard.pilot_segments()} == set(ids.values())


def test_exact_union_credit_and_all_original_family_boundaries(
    specimen: Specimen, inputs: tuple[Path, str]
) -> None:
    output, digest = inputs
    evidence = specimen.evidence
    receipt = read_json(output / "wave-inputs.json")
    audit = read_json(evidence.audit / "report.json")
    index = read_json(evidence.audit / "combined-capture/native-origins.json")["files"]
    assert "pilot_complete" not in receipt
    assert "pilot_capture_id" not in receipt
    assert receipt["pilot_union"]["combined_native"] == audit["combined_native"]
    assert receipt["pilot_union"]["attempts_sha256"] == file_sha(evidence.audit / "attempts.json")
    assert receipt["pilot_attempted_families"] == 200
    assert receipt["credited_positions"] == sum(f["record"]["output_len"] for f in index)
    assert receipt["remaining_possible_turns"] == 5645
    assert receipt["dispatch_authorized"] is False
    admission: list[tuple[int, str]] = []
    for i, name in enumerate(TRAIN_SHARDS):
        shard = load_wave_shard(output, i, receipt_sha256=digest)
        _assert_frozen_sources(shard.families, specimen.batch, name)
        assert len(shard.families) == 480
        assert [f.turns[0].shard_admission_order for f in shard.families] == list(range(480))
        admission.extend((f.turns[0].admission_order, f.balance.family_id) for f in shard.families)
        files = [f for f in index if f["owner"]["shard"] == name]
        assert shard.summary()["remaining_position_target"] == 1_000_000 - sum(
            f["record"]["output_len"] for f in files
        )
        assert next(shard.next_inputs())[0].admission_order == (1000 + i if i < 2 else 198 + i)
        if i < 2:
            _assert_consumed(shard, i, receipt["pilot_union"]["capture_ids"])
    assert sorted(admission) == list(enumerate(receipt["admission_family_ids"]))
    assert not read_json(evidence.v2_run / "reader-report/report.json")["calibration_complete"]
    assert not (evidence.tail_download / "capture/native-capture.json").exists()
    verified = verify_staged_union(
        output,
        digest,
        evidence.pilot_queues,
        evidence.v2_run / "download/capture",
        evidence.tail_download / "capture",
    )
    assert verified["remaining_position_target"] == sum(
        s["remaining_position_target"] for s in verified["shards"].values()
    )


def test_fixture_writer_and_merge_retain_each_original_record_once(
    specimen: Specimen, inputs: tuple[Path, str], tmp_path: Path
) -> None:
    output, digest = inputs
    e = specimen.evidence
    prior = e.v2_run / "download/capture"
    tail = e.tail_download / "capture"
    run = WaveRun(
        output,
        digest,
        e.pilot_queues,
        (tail, prior),
        str(uuid4()),
        32 * 2**30,
        tmp_path / "registry",
        target_positions=1,
    )
    engine = Engine(tmp_path, Renderer(REFERENCE_ASSETS))
    origins = {}
    for i in range(10):
        root = tmp_path / f"shard-{i}"
        end = write(run, i, root, engine)
        assert end["wave_positions"] == (0 if i < 2 else 8)
        origins[i] = WaveOrigin(root, end["journal_sha256"])
    assert [r.turn.admission_order for batch in engine.batches for r in batch] == list(
        range(200, 208)
    )
    first = load_wave_shard(output, 0, receipt_sha256=digest)
    journal = replay_journal(open_journal(run, origins[0].root, first, create=False), first)
    assert sum(f.balance().started for f in journal.families.values()) == 100
    joined = tmp_path / "merged"
    receipt = merge_wave_capture(run, origins, joined)
    assert receipt["all_shards_finished"] is True
    source = read_json(e.audit / "combined-capture/native-origins.json")["files"]
    rows = read_json(joined / "native-origins.json")["files"]
    assert [f for f in rows if f["origin"] != "wave"] == source
    assert len([f for f in source if f["origin"] == "v2"]) == 91
    assert any(f["origin"] == "tail" and f["parent_markers"] for f in source)
    assert list(joined.rglob("native-capture.json")) == [joined / "native-capture.json"]
    reader = NativeCaptureReader(joined, CANONICAL_ARMS["A"])
    try:
        mask = [(s.record_id, sum(s.loss_mask)) for _, s in reader.iter_split("train")]
        assert reader.manifest_sha256 == receipt["manifest_sha256"]
    finally:
        reader.close()
    assert mask == sorted(set(mask))
    assert sum(n for _, n in mask) == read_json(e.audit / "report.json")["fresh_positions"] + 64
    assert receipt["dispatch_authorized"] is False
    with pytest.raises(ValueError, match="both distinct"):
        replace(run, pilot_roots=(prior, prior)).authenticate()
    changed = tmp_path / "changed-tail"
    shutil.copytree(tail, changed)
    next(changed.rglob("hold.json")).unlink()
    with pytest.raises(ValueError, match="origin differs"):
        replace(run, pilot_roots=(prior, changed)).authenticate()


@pytest.mark.parametrize("damage", ["attempts", "missing_manifest"])
def test_damaged_audit_cannot_be_staged_or_repaired(
    specimen: Specimen, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    monkeypatch.setattr(native_wave_union, "APPROVED_TAIL", FIXTURE_AUTHORITY)
    e = specimen.evidence
    audit = tmp_path / "damaged-report"
    shutil.copytree(e.audit, audit)
    manifest = audit / "combined-capture/native-capture.json"
    if damage == "attempts":
        rows = json.loads((audit / "attempts.json").read_bytes())
        rows[0]["split"] = "val"
        put_json(audit / "attempts.json", rows, replace=True)
    else:
        manifest.unlink()
    with pytest.raises(
        (ValueError, FileNotFoundError), match=r"attempts\.json|native-capture\.json"
    ):
        stage_union_wave_inputs(specimen.batch, tmp_path / "unpublished", replace(e, audit=audit))
    assert not (tmp_path / "unpublished").exists()
    assert manifest.exists() == (damage != "missing_manifest")


@pytest.mark.parametrize("defect", ["partial", "finance", "manifest", "calls", "digest"])
def test_incomplete_evidence_never_produces_queues(tmp_path: Path, defect: str) -> None:
    audit, batch = tmp_path / "audit", tmp_path / "batch"
    audit.mkdir()
    batch.mkdir()
    body: Json = {
        "schema": SCHEMA,
        "qualification": "qualified",
        "issues": [],
        "ten_worker_dispatch_authorized": False,
        "policy": RETRY_ALL,
        "plan_sha256": APPROVED_PLAN,
        "source_capture_id": "original",
        "tail_capture_id": "new",
        "source_manifest_sha256": SOURCE_MANIFEST,
        "financial": {"settled": True, "receipt_sha256": "pin"},
        "shards": {
            name: {
                "attempted_families": 100,
                "clean_worker_return": True,
                "all_retries_observed": True,
                "unconfirmed_continuation_intents": [],
            }
            for name in SHARD_NAMES
        },
    }
    if defect == "partial":
        body["qualification"] = "partial"
    elif defect == "finance":
        body["financial"]["settled"] = False
    elif defect == "manifest":
        body["source_manifest_sha256"] = "different"
    elif defect == "calls":
        body["shards"]["shard-01"]["clean_worker_return"] = False
    put_json(audit / "report.json", body)
    pin = "0" * 64 if defect == "digest" else file_sha(audit / "report.json")
    other = tmp_path / "missing"
    evidence = UnionEvidence(
        other,
        other,
        other / "plan",
        "",
        other,
        audit,
        pin,
        other / "close",
        "",
        other / "finance",
        "pin",
    )
    with pytest.raises(
        ValueError, match=r"qualified|finance|V2 origin|clean returns|pinned evidence"
    ):
        stage_union_wave_inputs(batch, tmp_path / "queues", evidence)
    assert not (tmp_path / "queues").exists()


def test_mock_origin_cannot_be_used_as_the_operator_approved_tail(
    specimen: Specimen, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="separately approved tail"):
        stage_union_wave_inputs(specimen.batch, tmp_path / "unpublished", specimen.evidence)
    assert not (tmp_path / "unpublished").exists()


def test_postflight_price_matches_only_its_ten_actual_remaining_queues(
    inputs: tuple[Path, str], specimen: Specimen, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, digest = inputs
    audit = read_json(specimen.evidence.audit / "report.json")
    e = specimen.evidence
    original = read_json(specimen.evidence.audit / "combined-capture/native-origins.json")["files"]
    amounts = {
        name: sum(f["record"]["output_len"] for f in original if f["owner"]["shard"] == name)
        for name in TRAIN_SHARDS
    }
    reserve = read_json(specimen.batch / "queues/receipt.json")["train_shards"]
    rows = {}
    for i, name in enumerate(TRAIN_SHARDS):
        used = 100 if i < 2 else 0
        used_turns = len(read_json(e.pilot_queues / f"{name}.json")["turns"]) if used else 0
        rows[name] = {
            "families": 480,
            "possible_turns": reserve[name]["candidate_prefix_turns"],
            "pilot_positions_credited": amounts[name],
            "remaining_to_individual_1m": 1_000_000 - amounts[name],
            "already_attempted_families": used,
            "remaining_frozen_families": 480 - used,
            "remaining_possible_turns": reserve[name]["candidate_prefix_turns"] - used_turns,
        }
    attempts = file_sha(e.audit / "attempts.json")
    manifest = audit["combined_native"]["manifest_sha256"]
    postflight = {
        "fixture_only": True,
        "schema": "fixed-200-tail-measurements-v1",
        "source": "test-two-origin-postflight",
        "status": "qualified_combined_stop_for_separate_approval",
        "qualification_failures": [],
        "dispatch_authorized": False,
        "ten_worker_authorized": False,
        "finance": {
            "source": "offline-fixture",
            "settled": True,
            "published_total_usd": audit["financial"]["posted_total_usd"],
        },
        "paid_wave_calls": 0,
        "evidence": {
            "independent_audit_sha256": e.audit_sha256,
            "authority_sha256": e.authority_sha256,
            "attempts_sha256": attempts,
            "plan_sha256": APPROVED_PLAN,
            "settlement_sha256": e.finance_sha256,
            "provider_statement_sha256": audit["financial"]["provider_export_sha256"],
            "combined_manifest_sha256": manifest,
            "origin_index_sha256": audit["combined_native"]["origins_sha256"],
        },
        "step5_quote": {
            "schema": "fixed-200-v2-plus-tail-step-5-v1",
            "source": "offline-fixture",
            "source_capture_ids": {
                "v2": audit["source_capture_id"],
                "tail": audit["tail_capture_id"],
            },
            "billing_sha256": e.finance_sha256,
            "source_order_sha256": attempts,
            "combined_native_manifest_sha256": manifest,
            "fresh_positions": sum(amounts.values()),
            "remaining_physical_positions_to_ten_individual_targets": 10_000_000
            - sum(amounts.values()),
            "retained_replies": len(original),
            "attempted_families": 200,
            "dispatch_authorized": False,
            "ten_worker_authorized": False,
            "production_wave_dispatched": False,
            "recommended_additional_hard_cap_usd_now": 0,
            "decision": "fixture",
            "shards": rows,
            "frozen_reserve_only_scenario": {"fixture_only": True},
            "hypothetical_remaining_10m_at_pilot_yield": {"fixture_only": True},
        },
    }
    path = tmp_path / "fixture-price.json"
    put_json(path, postflight)
    with pytest.raises(ValueError, match="paid two-origin postflight"):
        verified_step5_quote(root, digest, path, file_sha(path))
    monkeypatch.setattr(
        native_wave_union, "POSTFLIGHT_SOURCE", ("test-two-origin-postflight", "offline-fixture")
    )
    result = verified_step5_quote(root, digest, path, file_sha(path))
    assert result["remaining_position_target"] == 10_000_000 - sum(amounts.values())
    assert result["dispatch_authorized"] is False
    rows["shard-01"]["pilot_positions_credited"] += 1
    put_json(path, postflight, replace=True)
    with pytest.raises(ValueError, match="differs from staged work: shard-01"):
        verified_step5_quote(root, digest, path, file_sha(path))
