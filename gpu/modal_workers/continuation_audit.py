"""Audit a V2 + tail union locally; neither an interrupted V2 nor a plan is a completed pilot."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from gpu.modal_workers.calibration_contract import (
    SHARD_NAMES,
    Json,
    canonical,
    capture_id,
    file_sha,
    put_json,
    read_json,
    require,
    sha,
)
from gpu.modal_workers.calibration_journal import entries
from gpu.modal_workers.calibration_queue import load_queue
from gpu.modal_workers.calibration_readback import (
    REFERENCE_ASSETS,
    VerifiedShards,
    seal_verified_download,
    verify_sealed_download,
)
from gpu.modal_workers.calibration_tail import tail_journal
from gpu.modal_workers.continuation_evidence import EXTERNAL, TASK_RETURNS, pinned, reopen_v2
from gpu.modal_workers.continuation_plan import RETRY_ALL, SCHEMA, load_shard_plan
from gpu.modal_workers.native_wave_imports import CAPTURE_RECIPE_SHA256, unique_native_files
from gpu.modal_workers.native_wave_journal import disjoint_roots, replay_journal
from gpu.modal_workers.native_wave_merge import _Origin, _seal, wave_native_files

if TYPE_CHECKING:
    from gpu.modal_workers.calibration_contract import Turn
    from gpu.modal_workers.calibration_queue import Queue
    from gpu.modal_workers.native_wave_imports import NativeFile, PilotImport
    from gpu.modal_workers.native_wave_inputs import WaveShard

_SHORT = 2048
_LONG_ROWS = {1116274, 722314}
_V1_CALL = "fc-01M8YSD15D1E9VWPGR3Q6V76RS"
_V1_ID = "f0fab5df-cfe4-4183-9f56-6ccf2022cdce"
_LIFETIME_CALLS = 6


def _worker_return(download: Path, shard: str, inv: Json, closeout: Json) -> bool:
    call = closeout["calls"][shard]
    result_path = download / "leases" / call["slot"] / "returned.json"
    require(
        result_path.resolve(strict=True).is_relative_to(download / "leases"),
        "Foreign worker return path.",
    )
    result = pinned(result_path, call["return_sha256"])
    started = read_json(result_path.with_name("started.json"))
    require(
        all(
            result[k] == started[k]
            for k in (
                "call_id",
                "app_id",
                "input_id",
                "lease_id",
                "output_volume_id",
                "capture_id",
                "slot",
                "plan_sha256",
                "queue_sha256",
                "code_sha256",
            )
        )
        and all(result[k] == call[k] for k in ("app_id", "call_id", "input_id", "slot"))
        and result["plan_sha256"] == closeout["plan_sha256"]
        and result["output_volume_id"] == closeout["volume_id"]
        and result["capture_id"] == closeout["capture_id"]
        and result["started"] <= result["finished"]
        and "error" not in result,
        "Unbound tail worker return.",
    )
    return all(result["result"].get(k) == v for k, v in inv.items())


def _closeout(path: Path | None, digest: str | None, plan: str, uid: str) -> Json | None:
    require((path is None) == (digest is None), "Supply the trusted closeout receipt hash.")
    if path is None or digest is None:
        return None
    body = pinned(path.resolve(strict=True), digest)
    require(
        body["plan_sha256"] == plan
        and body["capture_id"] == uid
        and body["volume_id"].startswith("vo-")
        and set(body["calls"]) == set(SHARD_NAMES),
        "Wrong tail closeout.",
    )
    calls = list(body["calls"].values())
    require(
        len({c["call_id"] for c in calls}) == len(calls)
        and len({c["input_id"] for c in calls}) == len(calls)
        and {c["app_id"] for c in calls} == set(body["stopped_apps"])
        and all(
            r["app_id"] == k and r["state"] == "stopped" and int(r["tasks"]) == 0
            for k, r in body["stopped_apps"].items()
        ),
        "Unresolved tail calls or live tasks.",
    )
    return body


def _finance(
    path: Path | None, digest: str | None, source: Path, calls: dict[str, set[str]], close: Json
) -> Json | None:
    require(
        (path is None) == (digest is None), "Supply the independently retained financial digest."
    )
    if path is None or digest is None:
        return None
    statement = pinned(path.resolve(strict=True), digest)
    ref = close["billing_export"]
    export = pinned((path.parent / ref["path"]).resolve(strict=True), ref["sha256"])
    require(
        statement["mode"] == "settle"
        and statement["run_id"] == "batch001-first200-native-tail-v1"
        and statement["ten_worker_authorized"] is False
        and statement["source_as_of_utc"] == export["as_of_utc"]
        and export["source"] == "modal-billing-report",
        "Wrong settled statement or billing export.",
    )
    v1 = read_json(source.parent / "glm53-batch001-calibration/pilot-billing-settled.json")
    v2 = read_json(source / "pilot-billing-latest.json")
    cpu = read_json(source / "read-only-target-probe/billing.json")
    require(
        v1["capture_id"] == _V1_ID
        and v2["capture_id"] == read_json(source / "control/volume.json")["capture_id"]
        and all(
            {v["call_id"] for v in b["leases"].values()} == calls[k]
            for k, b in (("v1", v1), ("v2", v2))
        ),
        "Prior financial capture or call identity differs.",
    )
    objects = {
        "v1": {*v1["app_ids"], v1["volume_id"]},
        "v2": {*v2["app_ids"], v2["volume_id"]},
        "cpu": {cpu["app"]},
        "tail": {*close["stopped_apps"], close["volume_id"]},
    }
    groups = set.union(*objects.values())
    require(len(groups) == sum(map(len, objects.values())), "Overlapping billed origins.")
    charged = _check_costs(statement, export, objects)
    within = (
        Decimal(statement["tail_envelope_usd"]) <= Decimal(69)
        and Decimal(statement["shared_liabilities_usd"]) <= Decimal(108)
        and Decimal(statement["cumulative_liabilities_usd"]) <= Decimal("148.59")
    )
    require(statement["within_caps"] is within, "Inconsistent continuation budget limits.")
    return {
        "receipt_sha256": digest,
        "provider_export_sha256": ref["sha256"],
        "posted_usd_by_segment": charged,
        "posted_total_usd": statement["combined_published_pilot_usd"],
        "settled": statement["within_caps"] is True and not statement["pending"],
    }


def _check_costs(statement: Json, export: Json, objects: dict[str, set[str]]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for group, members in objects.items():
        rows = [r for r in export["billing_rows"] if r["object_id"] in members]
        total = sum((Decimal(str(r["cost"])) for r in rows), Decimal(0))
        categories = statement["paid_by_scope_and_category_usd"][group].values()
        require(
            total.is_finite()
            and total >= 0
            and total == sum(map(Decimal, categories))
            and all(any(r["object_id"] == k for r in rows) for k in members if k.startswith("ap-")),
            "Scope missing from provider charges.",
        )
        observed[group] = str(total)
    require(
        sum(map(Decimal, observed.values())) == Decimal(statement["combined_published_pilot_usd"]),
        "Combined pilot accounting failed to include all segments.",
    )
    return observed


def _check_attempts(
    turn_id: str, prior: Json, attempts: list[Json], old: Json, policy: str
) -> None:
    if not attempts:
        return
    require(
        len(attempts) == 1
        and prior["decision"] in ("pending", "awaiting_ancestor", "held", EXTERNAL)
        and (prior["decision"] != "held" or turn_id in old["reviews"]),
        "Tail retried a terminal or unreviewed source turn.",
    )
    if prior["acknowledged_attempts"]:
        require(
            prior["decision"] == EXTERNAL and policy == RETRY_ALL,
            "Unapproved reissue across segments.",
        )


def _union_turns(queue: Queue, old: Json, new: list[Json], policy: str) -> tuple[Json, list[Json]]:
    by_id = {r["turn_id"]: r for r in new}
    source = {r["turn_id"]: r for r in old["dispositions"]}
    attempted = set()
    ledger = []
    acks = {r["turn_id"] for r in new for a in r["attempts"] if "external_id" in a}
    expected = {r["turn_id"] for r in source.values() if r["decision"] == EXTERNAL}
    missing = {r["turn_id"] for r in new if r["attempts"]} - acks
    for turn in queue.turns:
        prior = source[turn.turn_id]
        tail = by_id.get(turn.turn_id, {})
        attempts = tail.get("attempts", [])
        _check_attempts(turn.turn_id, prior, attempts, old, policy)
        if prior["acknowledged_attempts"] or turn.turn_id in acks:
            attempted.add(turn.family_id)
        ledger.append({**turn.address(), "original": prior, "continuation": tail})
    reissued = expected & acks
    return (
        {
            "attempted_families": len(attempted),
            "source_enqueues": sum(r["acknowledged_attempts"] for r in source.values()),
            "continuation_enqueues": len(acks),
            "external_cutoffs": len(expected),
            "reissued_external_cutoffs": len(reissued),
            "all_retries_observed": reissued == (expected if policy == RETRY_ALL else set()),
            "unconfirmed_continuation_intents": sorted(missing),
        },
        ledger,
    )


def _tail_records(  # noqa: PLR0913, PLR0917 - replay and bind this shard's host return
    root: Path,
    queue: Queue,
    info: Json,
    digest: str,
    shard: WaveShard,
    close: Json | None,
) -> tuple[VerifiedShards, bool, list[NativeFile]]:
    if not (root / queue.name).exists():
        return VerifiedShards(), False, []
    journal = tail_journal(root, queue, info, digest, shard, REFERENCE_ASSETS, create=False)
    replayed = replay_journal(journal, shard)
    current = replayed.verified
    clean = False
    if len(current.runs) == 1 and close is not None:
        (inv,) = current.runs.values()
        clean = (
            inv.get("durable_end") is True
            and inv["status"] in ("complete", "blocked")
            and not current.counts["engine_errors"]
            and not current.counts["engine_aborts"]
            and replayed.finished(journal.owner["target_positions"])
            and _worker_return(root.parent, queue.name, inv, close)
        )
    return current, clean, list(wave_native_files(root, journal.owner, current))


@dataclass
class _Union:
    files: list[NativeFile]
    tail_records: VerifiedShards = field(default_factory=VerifiedShards)
    tail_shards: dict[str, VerifiedShards] = field(default_factory=dict)
    outcomes: list[Json] = field(default_factory=list)
    shards: dict[str, Json] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)

    def add(self, q: Queue, root: Path, plan: Path, digest: str, close: Json | None) -> None:
        info, shard = load_shard_plan(plan.parent, digest, q)
        staged = pinned(plan.with_name(q.name + ".json"), info["shards"][q.name]["file_sha256"])
        current, clean, new_files = _tail_records(root, q, info, digest, shard, close)
        self.tail_shards[q.name] = current
        self.files.extend(new_files)
        self.tail_records.records.extend(current.records)
        summary, rows = _union_turns(q, staged, current.order, info["policy"])
        self.outcomes.extend(
            {
                **r,
                "source_capture_id": info["source_capture_id"],
                "tail_capture_id": capture_id(root),
            }
            for r in rows
        )
        self.shards[q.name] = {**summary, "clean_worker_return": clean}
        if (
            not clean
            or summary["attempted_families"] != len(q.families)
            or not summary["all_retries_observed"]
        ):
            self.issues.append(
                f"{q.name}: missing clean return, complete family coverage or complete retry set"
            )


def _native_metrics(ordered: list[NativeFile], checkpoint: Json, issues: list[str]) -> Json:
    (first,) = [f for f in ordered if f.record.record_id == checkpoint["turn_id"]]
    require(
        first.accepted_sha256 == checkpoint["marker_sha256"]
        and first.record.file_sha256 == checkpoint["tensor_sha256"],
        "Original controlled checkpoint lost.",
    )
    scopes = Counter("short" if f.record.prompt_len <= _SHORT else "long" for f in ordered)
    multi = [f.record.record_id for f in ordered if f.user_ordinal]
    long_rows = sorted(
        f.source_row for f in ordered if not f.user_ordinal and f.record.prompt_len > _SHORT
    )
    if not scopes["short"] or not set(long_rows) & _LONG_ROWS or not multi:
        issues.append("Missing real retained short/long/compatible successor evidence")
    return {
        "controlled_marker_sha256": first.accepted_sha256,
        "retained_replies": len(ordered),
        "fresh_positions": sum(f.record.output_len for f in ordered),
        "retained_input_lengths": dict(scopes),
        "original_long_rows_retained": long_rows,
        "compatible_successors": multi,
    }


def _financial_join(
    source: Path,
    close: Json | None,
    old_calls: set[str],
    path: Path | None,
    digest: str | None,
) -> Json | None:
    if close is None:
        return None
    calls = {
        "v1": {_V1_CALL},
        "v2": old_calls,
        "tail": {r["call_id"] for r in close["calls"].values()},
    }
    require(
        len(set.union(*calls.values())) == _LIFETIME_CALLS,
        "Expected six distinct lifetime GPU calls.",
    )
    return _finance(path, digest, source, calls, close)


@dataclass
class ContinuationReadback:
    """Original replayed journals, fixed-cohort attempts and the trainer join they establish."""

    v2: PilotImport
    prior_root: Path
    tail_root: Path
    union: _Union
    ordered: list[NativeFile]
    turns: dict[str, Turn]
    result: Json

    def ordered_attempts(self) -> list[Json]:
        """Return the original and tail attempts for every frozen turn in global admission order."""
        return sorted(self.union.outcomes, key=lambda r: (r["admission_order"], r["user_ordinal"]))

    def verify_report(self, directory: Path) -> None:
        """Compare an existing audit and both local trainer seals to the independent replay."""
        _publish_union(directory.resolve(strict=True), self, verify_only=True)


def replay_continuation(  # noqa: PLR0913 - independently pinned origins and settlement
    source: Path,
    queues: Path,
    plan_path: Path,
    plan_sha256: str,
    tail_download: Path,
    *,
    closeout_path: Path | None = None,
    closeout_sha256: str | None = None,
    finance_path: Path | None = None,
    finance_sha256: str | None = None,
) -> ContinuationReadback:
    """Reopen both raw origins and their closeout without publishing or repairing files."""
    source, queues, plan, download = (
        p.resolve(strict=True) for p in (source, queues, plan_path, tail_download)
    )
    root = download / "capture"
    require(disjoint_roots(source, download), "Use disjoint capture origins.")
    inputs = [load_queue(queues / (n + ".json")) for n in SHARD_NAMES]
    origin = reopen_v2(
        source,
        queues,
        inputs,
        tasks=plan.with_name("provider-terminal-inputs.json"),
        tasks_sha256=TASK_RETURNS,
    )
    uid, policy = capture_id(root), pinned(plan, plan_sha256)["policy"]
    entries(root, {*SHARD_NAMES, "calibration-run.json", "native-capture.json"})
    close = _closeout(closeout_path, closeout_sha256, plan_sha256, uid)
    if close is not None:
        entries(download / "leases", {v["slot"] for v in close["calls"].values()})
    union = _Union([f for shard in origin.imported.shards.values() for f in shard.native_files()])
    for q in inputs:
        union.add(q, root, plan, plan_sha256, close)
    turns = {t.turn_id: t for q in inputs for t in q.turns}
    ordered = unique_native_files(union.files, training=turns.values())
    tail_manifest = (
        verify_sealed_download(root, union.tail_records, CAPTURE_RECIPE_SHA256)
        if (root / "native-capture.json").is_file()
        else None
    )
    metrics = _native_metrics(ordered, origin.checkpoint, union.issues)
    old_calls = {s["call_id"] for s in origin.slots.values()} | {origin.checkpoint["call"]}
    finances = _financial_join(source, close, old_calls, finance_path, finance_sha256)
    if finances is None or not finances["settled"]:
        union.issues.append("Financial reconciliation is missing or unsettled")
    result = {
        "schema": SCHEMA,
        "qualification": "partial" if union.issues else "qualified",
        "issues": union.issues,
        "source_capture_id": origin.imported.capture_id,
        "tail_capture_id": uid,
        "plan_sha256": plan_sha256,
        "policy": policy,
        "source_manifest_sha256": origin.imported.shards[SHARD_NAMES[0]].origin_manifest_sha256,
        "tail_manifest_sha256": tail_manifest,
        **metrics,
        "shards": union.shards,
        "financial": finances,
        "ten_worker_dispatch_authorized": False,
    }
    return ContinuationReadback(
        origin.imported, source / "download/capture", root, union, ordered, turns, result
    )


def _publish_union(
    report: Path, replay: ContinuationReadback, *, verify_only: bool = False
) -> None:
    union, result = replay.union, replay.result
    trainer = report / "combined-capture"
    if not verify_only:
        report.mkdir(parents=True)
        trainer.mkdir()

    def publish(path: Path, body: object) -> None:
        if verify_only:
            require(file_sha(path) == sha(canonical(body) + b"\n"), f"Audit differs: {path.name}")
        else:
            put_json(path, body)

    origins = [
        _Origin("v2", replay.prior_root, f)
        if f.owner["capture_id"] == result["source_capture_id"]
        else _Origin("tail", replay.tail_root, f)
        for f in replay.ordered
    ]
    result["combined_native"] = _seal(trainer, origins, replay.turns, verify_only=verify_only)
    if union.tail_records.records:
        tail_copy = trainer / "origins/tail" / result["tail_capture_id"]
        seal = verify_sealed_download if verify_only else seal_verified_download
        sealed_tail = seal(tail_copy, union.tail_records, CAPTURE_RECIPE_SHA256)
        require(
            result["tail_manifest_sha256"] in (None, sealed_tail),
            "Tail manifest differs after copy.",
        )
        result["tail_manifest_sha256"] = sealed_tail
    publish(
        report / "tail-source-order.json",
        [r["continuation"] for r in union.outcomes if r["continuation"]],
    )
    publish(
        report / "attempts.json",
        replay.ordered_attempts(),
    )
    publish(
        report / "union.json",
        [
            {
                "turn_id": f.record.record_id,
                "capture_id": f.owner["capture_id"],
                "file": f.record.file,
                "marker_sha256": f.accepted_sha256,
                "tensor_sha256": f.record.file_sha256,
                "positions": f.record.output_len,
                "parent_markers": list(f.parent_markers),
            }
            for f in replay.ordered
        ],
    )
    publish(report / "report.json", result)


def audit_continuation(  # noqa: PLR0913, PLR0917 - preserve the controller's audit interface
    source: Path,
    queues: Path,
    plan_path: Path,
    plan_sha256: str,
    tail_download: Path,
    report_dir: Path,
    *,
    closeout_path: Path | None = None,
    closeout_sha256: str | None = None,
    finance_path: Path | None = None,
    finance_sha256: str | None = None,
) -> Json:
    """Reopen both origins; report partial unless all capture and billing checks pass."""
    report = report_dir.resolve()
    require(
        all(disjoint_roots(report, p) for p in (source, queues, plan_path.parent, tail_download))
        and not report.exists(),
        "Use disjoint origins and a fresh audit directory.",
    )
    replay = replay_continuation(
        source,
        queues,
        plan_path,
        plan_sha256,
        tail_download,
        closeout_path=closeout_path,
        closeout_sha256=closeout_sha256,
        finance_path=finance_path,
        finance_sha256=finance_sha256,
    )
    _publish_union(report, replay)
    return replay.result


def main() -> None:
    """Audit downloaded records only. No training or generation is exposed."""
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "queues", "plan_path", "plan_sha256", "tail_download", "report_dir"):
        p.add_argument(name, type=str if name == "plan_sha256" else Path)
    for key in ("closeout", "finance"):
        p.add_argument(f"--{key}-path", type=Path)
        p.add_argument(f"--{key}-sha256")
    print(audit_continuation(**vars(p.parse_args()))["qualification"])  # noqa: T201


if __name__ == "__main__":
    main()
