"""Stage the ten train queues from a qualified V2 + tail audit on local disk."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from gpu.modal_workers.calibration_contract import (
    FAMILIES_PER_SHARD,
    SHARD_NAMES,
    Json,
    canonical,
    capture_id,
    require,
    sha,
)
from gpu.modal_workers.calibration_queue import release_receipt
from gpu.modal_workers.continuation_audit import replay_continuation
from gpu.modal_workers.continuation_evidence import SOURCE_MANIFEST, TASK_RETURNS, pinned
from gpu.modal_workers.continuation_plan import RETRY_ALL, SCHEMA
from gpu.modal_workers.native_wave_imports import (
    import_verified_shard,
    unique_native_files,
    verified_pilot_queues,
)
from gpu.modal_workers.native_wave_inputs import (
    TRAIN_SHARDS,
    UNION_SCHEMA,
    _pinned_json,
    _training_turns,
    load_wave_shard,
    publish_wave_inputs,
)
from gpu.modal_workers.native_wave_journal import (
    capture_tree_sha256,
    disjoint_roots,
    verify_union_origins,
)

# Original retry-all plan with the seven semantic holds still in force.
APPROVED_PLAN = "9fa5093525ffc07c0cf85b0d6860edcb881a3af8733d8bedff43aff4c6cf83e9"
APPROVED_TAIL = ("operator", "eda60eab8ee803d9126062bef335d8057d00194093d7b93fe53141c80008cdee")
POSTFLIGHT_SOURCE = ("paid-v2-plus-tail", "modal-billing-report")


def _qualified(report: Json, finance_sha256: str) -> None:
    require(
        report.get("schema") == SCHEMA
        and report.get("qualification") == "qualified"
        and report.get("issues") == []
        and report.get("ten_worker_dispatch_authorized") is False,
        "A fully qualified, offline continuation audit is required.",
    )
    require(
        report["source_manifest_sha256"] == SOURCE_MANIFEST
        and report["plan_sha256"] == APPROVED_PLAN
        and report["policy"] == RETRY_ALL
        and report["source_capture_id"] != report["tail_capture_id"],
        "Wrong stopped V2 origin or approved tail plan.",
    )
    finance = report.get("financial") or {}
    require(
        finance.get("settled") is True and finance.get("receipt_sha256") == finance_sha256,
        "Missing or different settled finance.",
    )
    require(set(report["shards"]) == set(SHARD_NAMES), "Expected both fixed pilot shards.")
    for shard in report["shards"].values():
        require(
            shard["attempted_families"] == FAMILIES_PER_SHARD
            and shard["clean_worker_return"] is True
            and shard["all_retries_observed"] is True
            and shard["unconfirmed_continuation_intents"] == [],
            "Missing clean returns, acknowledged families or resolved retries.",
        )


@dataclass(frozen=True)
class UnionEvidence:
    """Quiescent input paths and independently retained digests; no dispatch authority."""

    v2_run: Path
    pilot_queues: Path
    tail_plan: Path
    authority_sha256: str
    tail_download: Path
    audit: Path
    audit_sha256: str
    closeout: Path
    closeout_sha256: str
    finance: Path
    finance_sha256: str

    def verify_authority(self, report: Json) -> None:
        """Bind both actual host returns to the controller's independently pinned tail authority."""
        plan = self.tail_plan.resolve(strict=True)
        info = pinned(plan, APPROVED_PLAN)
        auth = pinned(plan.with_name("authority.json"), self.authority_sha256)
        require(
            (auth["approved_by"], auth["approval_ref"]) == APPROVED_TAIL,
            "Not the separately approved tail authority.",
        )
        close = pinned(self.closeout.resolve(strict=True), self.closeout_sha256)
        expected = {
            "decision": "authorize-separate-two-shard-continuation",
            "shards": list(SHARD_NAMES),
            "policy": RETRY_ALL,
            "plan_sha256": APPROVED_PLAN,
            "source_capture_id": report["source_capture_id"],
            "capture_id": report["tail_capture_id"],
            "source_volume_id": info["source_volume_id"],
            "output_volume_id": close["volume_id"],
            "task_returns_sha256": TASK_RETURNS,
        }
        require(
            all(auth[k] == v for k, v in expected.items())
            and auth["ten_worker_authorized"] is False,
            "Tail authority differs from audit.",
        )
        root = self.tail_download.resolve(strict=True) / "leases"
        for call in close["calls"].values():
            path = root / call["slot"] / "returned.json"
            require(path.resolve(strict=True).is_relative_to(root), "Foreign host return.")
            returned = pinned(path, call["return_sha256"])
            require(
                returned["authority_sha256"] == self.authority_sha256
                and returned["source_volume_id"] == info["source_volume_id"],
                "Return differs from authorized tail.",
            )

    def capture_hashes(self) -> dict[str, str]:
        """Identify both original capture trees, including attempts yielding no training data."""
        roots = (self.v2_run / "download/capture", self.tail_download / "capture")
        return {capture_id(p.resolve(strict=True)): capture_tree_sha256(p) for p in roots}

    def protect(self, batch: Path, output: Path) -> None:
        """Keep preparation out of every source tree and require a fresh output."""
        sources = (
            batch,
            self.v2_run,
            self.pilot_queues,
            self.tail_plan.parent,
            self.tail_download,
        )
        protected = (*sources, self.audit, self.finance.parent, self.closeout.parent)
        require(
            not output.exists() and all(disjoint_roots(output, p) for p in protected),
            "Use a new output directory disjoint from all evidence.",
        )
        require(
            all(disjoint_roots(self.audit, p) for p in sources),
            "Audit and input origins must be disjoint.",
        )


def stage_union_wave_inputs(batch_root: Path, output_dir: Path, evidence: UnionEvidence) -> str:
    """Replay both real owners and the audit, then publish only the remaining train work."""
    batch, output = batch_root.resolve(strict=True), output_dir.resolve()
    evidence.protect(batch, output)
    audit = evidence.audit.resolve(strict=True)
    report = pinned(audit / "report.json", evidence.audit_sha256)
    _qualified(report, evidence.finance_sha256)
    evidence.verify_authority(report)
    receipt = release_receipt(batch)
    turns = _training_turns(batch, receipt)
    verified_pilot_queues(evidence.pilot_queues, {t.turn_id: t for t in turns})
    before = evidence.capture_hashes()
    replay = replay_continuation(
        evidence.v2_run,
        evidence.pilot_queues,
        evidence.tail_plan,
        APPROVED_PLAN,
        evidence.tail_download,
        closeout_path=evidence.closeout,
        closeout_sha256=evidence.closeout_sha256,
        finance_path=evidence.finance,
        finance_sha256=evidence.finance_sha256,
    )
    replay.verify_report(evidence.audit)
    require(
        replay.result == report and sha(canonical(report) + b"\n") == evidence.audit_sha256,
        "Replayed audit differs from the independently pinned report.",
    )
    tail = {
        name: import_verified_shard(replay.tail_root, name, replay.union.tail_shards[name], None)
        for name in SHARD_NAMES
    }
    segments = (*replay.v2.shards.values(), *tail.values())
    files = unique_native_files((f for s in segments for f in s.native_files()), training=turns)
    require(files == replay.ordered, "Imported records differ from the authoritative union.")
    invocations = [i for s in segments for i in s.invocation_receipts]
    require(len(invocations) == len(set(invocations)), "Repeated invocation across pilot origins.")
    require(before == evidence.capture_hashes(), "Pilot origin changed during qualification.")
    binding = {
        "capture_tree_sha256": before,
        "capture_ids": {"v2": report["source_capture_id"], "tail": report["tail_capture_id"]},
        "source_manifest_sha256": SOURCE_MANIFEST,
        "tail_manifest_sha256": report["tail_manifest_sha256"],
        "combined_native": report["combined_native"],
        "attempts_sha256": sha(canonical(replay.ordered_attempts()) + b"\n"),
        "audit_sha256": evidence.audit_sha256,
        "authority_sha256": evidence.authority_sha256,
        "plan_sha256": APPROVED_PLAN,
        "closeout_sha256": evidence.closeout_sha256,
        "financial": report["financial"],
    }
    return publish_wave_inputs(
        batch, output, turns, replay.v2, receipt, tail, {"pilot_union": binding}
    )


def verify_staged_union(
    inputs: Path, receipt_sha256: str, pilot_queues: Path, v2_capture: Path, tail_capture: Path
) -> Json:
    """Verify all ten staged queues and both detached origins under the independent receipt hash."""
    root = inputs.resolve(strict=True)
    receipt = _pinned_json(root / "wave-inputs.json", receipt_sha256)
    require(receipt["schema"] == UNION_SCHEMA, "Expected a qualified union receipt.")
    shards = [
        load_wave_shard(root, i, receipt_sha256=receipt_sha256) for i in range(len(TRAIN_SHARDS))
    ]
    verify_union_origins(receipt["pilot_union"], (v2_capture, tail_capture), pilot_queues, shards)
    summaries = {s.name: s.summary() for s in shards}
    for name, summary in summaries.items():
        pinned_summary = receipt["shards"][name]
        require(
            {**summary, "file_sha256": pinned_summary["file_sha256"]} == pinned_summary,
            f"Reopened queue differs from receipt: {name}",
        )
    for key in (
        "pilot_attempted_families",
        "credited_positions",
        "retained_replies",
        "remaining_position_target",
    ):
        require(
            sum(s[key] for s in summaries.values()) == receipt[key], f"Union total differs: {key}"
        )
    return {
        "dispatch_authorized": False,
        "receipt_sha256": receipt_sha256,
        "pilot_attempted_families": receipt["pilot_attempted_families"],
        "credited_positions": receipt["credited_positions"],
        "remaining_position_target": receipt["remaining_position_target"],
        "shards": summaries,
    }


def verified_step5_quote(
    inputs: Path, receipt_sha256: str, postflight: Path, postflight_sha256: str
) -> Json:
    """Match the measurement owner's qualified price and per-shard supply to these staged bytes."""
    root = inputs.resolve(strict=True)
    wave = _pinned_json(root / "wave-inputs.json", receipt_sha256)
    require(wave["schema"] == UNION_SCHEMA, "Pricing requires a qualified union handoff.")
    union = wave["pilot_union"]
    measured = pinned(postflight.resolve(strict=True), postflight_sha256)
    require(
        measured["schema"] == "fixed-200-tail-measurements-v1"
        and (measured["source"], measured["finance"]["source"]) == POSTFLIGHT_SOURCE,
        "Expected the paid two-origin postflight and its provider settlement.",
    )
    require(
        measured["status"] == "qualified_combined_stop_for_separate_approval"
        and measured["qualification_failures"] == []
        and measured["dispatch_authorized"] is False
        and measured["ten_worker_authorized"] is False
        and measured["finance"]["settled"] is True
        and measured["paid_wave_calls"] == 0,
        "The postflight has no qualified, settled step-5 price.",
    )
    ids = measured["evidence"]
    expected = {
        "independent_audit_sha256": union["audit_sha256"],
        "authority_sha256": union["authority_sha256"],
        "attempts_sha256": union["attempts_sha256"],
        "plan_sha256": union["plan_sha256"],
        "settlement_sha256": union["financial"]["receipt_sha256"],
        "provider_statement_sha256": union["financial"]["provider_export_sha256"],
        "combined_manifest_sha256": union["combined_native"]["manifest_sha256"],
        "origin_index_sha256": union["combined_native"]["origins_sha256"],
    }
    require(all(ids[k] == v for k, v in expected.items()), "Postflight evidence hashes differ.")
    require(
        Decimal(measured["finance"]["published_total_usd"])
        == Decimal(union["financial"]["posted_total_usd"]),
        "Postflight charges differ from settled audit.",
    )
    quote = measured["step5_quote"]
    require(
        quote["schema"] == "fixed-200-v2-plus-tail-step-5-v1"
        and quote["source"] == measured["finance"]["source"]
        and quote["source_capture_ids"] == union["capture_ids"]
        and quote["billing_sha256"] == expected["settlement_sha256"]
        and quote["source_order_sha256"] == expected["attempts_sha256"]
        and quote["combined_native_manifest_sha256"] == expected["combined_manifest_sha256"]
        and quote["fresh_positions"] == wave["credited_positions"]
        and quote["retained_replies"] == wave["retained_replies"]
        and quote["attempted_families"] == wave["pilot_attempted_families"],
        "Quote origin or denominators differ.",
    )
    require(
        quote["dispatch_authorized"] is False
        and quote["ten_worker_authorized"] is False
        and quote["production_wave_dispatched"] is False
        and quote["recommended_additional_hard_cap_usd_now"] == 0,
        "Expected an unapproved price only.",
    )
    require(
        quote["remaining_physical_positions_to_ten_individual_targets"]
        == wave["remaining_position_target"],
        "Quoted remaining position target differs.",
    )
    require(set(quote["shards"]) == set(TRAIN_SHARDS), "Price must cover exactly ten train shards.")
    for i, name in enumerate(TRAIN_SHARDS):
        s = load_wave_shard(root, i, receipt_sha256=receipt_sha256).summary()
        priced = quote["shards"][name]
        require(
            priced["families"] == s["families"]
            and priced["possible_turns"] == s["reviewed_turns"]
            and priced["pilot_positions_credited"] == s["credited_positions"]
            and priced["remaining_to_individual_1m"] == s["remaining_position_target"]
            and priced["already_attempted_families"] == s["pilot_attempted_families"]
            and priced["remaining_frozen_families"] == s["families"] - s["pilot_attempted_families"]
            and priced["remaining_possible_turns"] == s["remaining_possible_turns"],
            f"Price differs from staged work: {name}",
        )
    return {
        "dispatch_authorized": False,
        "decision": quote["decision"],
        "receipt_sha256": receipt_sha256,
        "postflight_sha256": postflight_sha256,
        "remaining_position_target": wave["remaining_position_target"],
        "frozen_reserve_only_scenario": quote["frozen_reserve_only_scenario"],
        "hypothetical_remaining_10m_at_pilot_yield": quote[
            "hypothetical_remaining_10m_at_pilot_yield"
        ],
        "recommended_additional_hard_cap_usd_now": 0,
    }


def main() -> None:
    """Prepare local inputs or check their price against a separately produced postflight."""
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage", help="write ten local queue inputs atomically")
    for key in ("batch_root", "output_dir"):
        stage.add_argument(key, type=Path)
    for key in UnionEvidence.__dataclass_fields__:
        stage.add_argument(
            "--" + key.replace("_", "-"),
            required=True,
            type=str if key.endswith("sha256") else Path,
        )
    price = commands.add_parser(
        "check-price", help="check the postflight quote against those inputs"
    )
    for key in ("inputs", "receipt_sha256", "postflight", "postflight_sha256"):
        price.add_argument(key, type=str if key.endswith("sha256") else Path)
    verify = commands.add_parser("verify", help="reopen a stage receipt and both raw origins")
    for key in ("inputs", "receipt_sha256", "pilot_queues", "v2_capture", "tail_capture"):
        verify.add_argument(key, type=str if key.endswith("sha256") else Path)
    args = vars(p.parse_args())
    command = args.pop("command")
    if command == "stage":
        digest = stage_union_wave_inputs(
            args.pop("batch_root"), args.pop("output_dir"), UnionEvidence(**args)
        )
        result = {"dispatch_authorized": False, "receipt_sha256": digest}
    elif command == "check-price":
        result = verified_step5_quote(**args)
    else:
        result = verify_staged_union(**args)
    print(canonical(result).decode())  # noqa: T201


if __name__ == "__main__":
    main()
