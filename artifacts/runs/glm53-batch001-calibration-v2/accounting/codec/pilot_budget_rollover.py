"""Offline v1/v2 budget reconciliation. No provider client, reservation writer, or launch operation."""

import argparse
import base64
import copy
import json
import os
import re
from datetime import UTC, datetime
from decimal import Decimal as D
from pathlib import Path
from uuid import UUID

from pilot_limits import EGRESS_RATE, FIRST_CONNECTOR_BYTES, RATE, VOLUME_RATE, priced_pilot
from pilot_settlement import (CAP, CATEGORIES, CUMULATIVE, EXPERIMENT, FROZEN, GIB, bucket, canonical,
                              charge_category, charge_totals, decimal, digest, fingerprint, read, require, utc)

V1 = "batch001-first200-native-calibration-v1"
V2 = "batch001-first200-native-calibration-v2"
OLD_HOLD = V1 + "-unposted-charges"
NEW_HOLD = V2 + "-unposted-charges"
OLD_CAPTURE = "f0fab5df-cfe4-4183-9f56-6ccf2022cdce"
OLD_VOLUME = "vo-jPDNJhxnCpxipOJizEjEqi"
V1_ROOT, V2_ROOT = "glm53-batch001-calibration", "glm53-batch001-calibration-v2"
FILES = ("pilot_settlement.py", "pilot_observations.py", "audit_pilot_native.py", "pilot_projection.py",
         "pilot_limits.py", "pilot_receipts.py")
FIRST = "shard0-prove-recovery"


def sha256_hex(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def old_evidence(record, ledger):
    """Accept only the archived no-generation failure, not a new failed/partially productive attempt."""
    require(record.name == V1_ROOT, "wrong v1 record namespace")
    bill = read(record / "pilot-billing-latest.json")
    state = ledger["fixed_200_accounting"]
    require(read(record / "pilot-billing-settled.json") == bill and bill["settled"] is True and not bill["pending"]
            and bill["source"] == "modal-billing-report" and (bill["run_id"], bill["capture_id"], bill["volume_id"]) ==
            (V1, OLD_CAPTURE, OLD_VOLUME) and state["statement_sha256"] == fingerprint(bill)
            and read(record / "billing-observations" / (fingerprint(bill) + ".json")) == bill,
            "v1 settlement is not the archived provider statement bound to the ledger")
    down, counts = read(record / "volume-readback.json"), read(record / "reader-report/report.json")
    partial = read(record / "partial-observations.json")
    terminal, vol = read(record / "control/terminal-decision.json"), read(record / "control/volume.json")
    require(digest(record / "volume-readback.json") == bill["volume_readback_sha256"]
            and digest(record / "control/terminal-decision.json") == bill["terminal_decision_sha256"]
            and terminal["kind"] == "deliberately_stopped_partial" and terminal["ten_worker_calls"] == 0
            and vol["id"] == down["volume_id"] == OLD_VOLUME and vol["capture_id"] == OLD_CAPTURE
            and down["run"] == counts.get("run_id", V1) == V1 and down["capture_id"] == counts["capture_id"] == OLD_CAPTURE
            and down["queues"] == FROZEN and counts["status"] == "incomplete" and counts["manifest_sha256"] is None
            and not counts["discrepancies"] and partial["status"] == "measured_ineligible"
            and partial["evidence"]["reader_report_sha256"] == digest(record / "reader-report/report.json")
            and not (record / "control/collect").exists(), "wrong v1 terminal decision, UUID, queue or reader")
    for k in ("attempted_families", "acknowledged_enqueues", "retained_replies", "fresh_positions", "attempt_directories"):
        require(counts["counts"][k] == partial["source_accounting"]["counts"][k] == 0, "v1 credit or unknown work cannot roll")
    require(read(record / "download/capture/calibration-run.json") == {"capture_id": OLD_CAPTURE}, "foreign downloaded UUID")
    actual = {}
    for p in (record / "download").rglob("*"):
        require(not p.is_symlink(), "aliased v1 evidence")
        if p.is_file():
            require(p.stat().st_nlink == 1, "aliased v1 file")
            actual[p.relative_to(record / "download").as_posix()] = {"bytes": p.stat().st_size, "sha256": digest(p)}
    require(actual == down["objects"] and sum(v["bytes"] for v in actual.values()) == down["bytes"] == 4907,
            "v1 immutable download changed")
    require(set(bill["leases"]) == {FIRST} and len(bill["app_ids"]) == 1, "unexpected v1 attempted call count")
    call = bill["leases"][FIRST]
    require(call["returned"] == read(record / "download/leases" / FIRST / "returned.json")
            and call["returned"]["error"] == "Aliased file: /weights/weights/target/chat_template.jinja"
            and call["call_id"] == call["returned"]["call_id"] and call["returned"]["app_id"] == bill["app_ids"][0],
            "not the pre-model v1 failure")
    require(ledger["experiment_id"] == EXPERIMENT and decimal(ledger["cap_usd"]) == CUMULATIVE
            and set(state["bookings"]) == set(bill["bookings"]) and state["rows"] == bill["provider_rows"]
            and state["capture_id"] == OLD_CAPTURE and state["volume_id"] == OLD_VOLUME,
            "v1 finances do not match this budget")
    old = [r for r in ledger["completed_runs"] if r["run_id"] == V1 or r["run_id"].startswith(V1 + "-posted-")]
    require([r["run_id"] for r in old] == bill["bookings"] and all(
        sum((decimal(r[k + "_usd"]) for r in old), D(0)) == decimal(bill["published_by_category_usd"][k])
        for k in CATEGORIES), "missing or double-booked v1 charge")
    return bill


def cumulative_rows(rows):
    amounts = {bucket(r): decimal(r["cost"]) for r in rows}
    require(len(amounts) == len(rows), "duplicate hourly resource bucket")
    return amounts


def current_exposure(record, ledger, export):
    bill = old_evidence(record, ledger)
    auth = read(record / "pilot-authorization.json")
    require(digest(record / "pilot-authorization.json") == bill["authorization_sha256"], "foreign v1 authorization")
    require((export["run_id"], export["volume_id"], export["capture_id"], export["source"]) ==
            (V1, OLD_VOLUME, OLD_CAPTURE, "modal-billing-report") and utc(export["as_of_utc"]) >= utc(bill["as_of_utc"])
            and utc(export["period_start_utc"]) <= utc(bill["period_start_utc"])
            and utc(export["as_of_utc"]) <= utc(export["period_end_utc"])
            and utc(export["as_of_utc"]) <= datetime.now(UTC), "foreign, stale or incomplete v1 provider snapshot")
    app, = bill["app_ids"]
    stopped, = [r for r in export["apps"] if r["app_id"] == app]
    require(stopped == bill["apps"][app] and stopped["description"] == V1 + "-interrupt"
            and stopped["state"] == "stopped" and int(stopped["tasks"]) == 0
            and not any(r.get("description", "").startswith(V1 + "-") and r["app_id"] != app for r in export["apps"]),
            "unreconciled predecessor App")
    rows = [r for r in export["billing_rows"] if r["object_id"] in (OLD_VOLUME, app)]
    require(all(r.get("environment", r.get("environment_name")) == "main" and
                utc(export["period_start_utc"]) <= bucket(r)[1] <= utc(export["as_of_utc"])
                and (r["object_id"] == OLD_VOLUME or r["description"] == stopped["description"]) for r in rows)
            and not any(r["object_id"] not in (app, OLD_VOLUME) and r.get("description", "").startswith(V1 + "-")
                        for r in export["billing_rows"]), "unexpected precursor charge or object")
    old, new = cumulative_rows(bill["provider_rows"]), cumulative_rows(rows)
    require(all(k in new and new[k] >= v for k, v in old.items()), "credit or removed v1 bucket requires owner reconciliation")
    totals = charge_totals(rows, OLD_VOLUME)
    require(not totals["unclassified"], "unclassified predecessor resource requires reconciliation")
    delta = {k: v - decimal(bill["published_by_category_usd"][k]) for k, v in totals.items()}
    require(min(delta.values()) >= 0, "negative category adjustment")
    # Dedicated App lifetime covers every container, with one allowed four-GPU invocation.
    lifetime = decimal((utc(stopped["stopped_at"]) - utc(stopped["created_at"])).total_seconds()) + D(2)
    require(lifetime > 2, "invalid App lifetime")
    published_compute = totals["gpu"] + totals["cpu_ram"]
    compute_ceiling = (lifetime + D(35)) * RATE  # keep the entire priced tail after observed teardown.
    unmatched_compute = max(D(0), compute_ceiling - published_compute)
    vol_egress = sum((decimal(r["cost"]) for r in rows if r["object_id"] == OLD_VOLUME
                      and charge_category(r["resource"], True) == "egress"), D(0))
    transfer = max(D(0), decimal(bill["readback_and_peek_egress_ceiling_usd"]) - vol_egress)
    misc = decimal(auth["limits"]["other_allowance_usd"])
    storage = decimal(bill["nominal_month_storage_usd"])
    # Previous unrelated Volumes must keep the existing historical provision.
    history = auth["historical_volume_exposure"]
    prior_ledger_gib = decimal(ledger["storage_gib"]) - decimal(bill["storage_gib_booked"]) - sum(
        (decimal(row["storage_gib"]) for row in ledger["completed_runs"]
         if row["run_id"] == V2 or row["run_id"].startswith(V2 + "-posted-")), D(0))
    history_extra = (decimal(history["posted_egress"]) + decimal(history["other_posted"])
                     + decimal(history["unposted_transfer_allowance"]) + max(D(0),
                       max(decimal(history["posted_volume_storage"]), decimal(history["logical_storage_by_month"]))
                       - prior_ledger_gib * VOLUME_RATE))
    # Keep the original unrelated historical provision independent of float storage updates in the ledger.
    if "fixed_200_envelope" in ledger:
        history_extra = decimal(ledger["fixed_200_envelope"]["historical_extra_usd"])
    return {"bill": bill, "export_sha256": fingerprint(export), "as_of_utc": export["as_of_utc"], "rows": rows,
            "posted": sum(totals.values()), "posted_compute": published_compute, "totals": totals, "delta": delta,
            "provider_app_lifetime_seconds_including_2s_rounding": lifetime, "compute_bound_including_35s_tail": compute_ceiling,
            "unposted_compute_bound": unmatched_compute, "unposted_egress_bound": transfer, "unposted_misc_bound": misc,
            "old_month_storage_already_in_ledger": storage, "unposted_hold": unmatched_compute + transfer + misc,
            "historical_extra": history_extra}


def plan(record, ledger, export, proposed=None):
    """Price one possible fresh attempt; never infer allocation authority from available money."""
    exp = current_exposure(record, ledger, export)
    require(set(ledger["reservations"]) == {OLD_HOLD} and decimal(ledger["reservations"][OLD_HOLD]["estimated_usd"]) ==
            decimal(exp["bill"]["unposted_allowance_usd"]), "original hold is missing or another reservation exists")
    proposed = decimal(priced_pilot()["reservation_usd"] if proposed is None else proposed)
    history = exp["historical_extra"]
    late = sum(exp["delta"].values(), D(0))
    eligible_shared = CAP - exp["posted"] - exp["old_month_storage_already_in_ledger"] - exp["unposted_hold"]
    eligible_cumulative = (CUMULATIVE - decimal(ledger["spent_usd"]) - late - decimal(ledger["storage_gib"]) * VOLUME_RATE
                           - history - exp["unposted_hold"])
    maximum = min(eligible_shared, eligible_cumulative)
    return {"status": "not_authorized", "v1": V1, "v2": V2, "v1_capture_id": OLD_CAPTURE,
            "v1_volume_id": OLD_VOLUME, "old_budget_statement_sha256": fingerprint(exp["bill"]),
            "old_provider_export_sha256": exp["export_sha256"], "v1_accepted_families": 0, "v1_fresh_positions": 0,
            "v1_paid_calls": 1, "v2_proposed_new_calls": 3, "aggregate_possible_calls": 4,
            "published_v1_categories_usd": {k: str(v) for k, v in exp["totals"].items()},
            **{k: str(exp[k]) for k in ("posted", "posted_compute", "provider_app_lifetime_seconds_including_2s_rounding",
               "compute_bound_including_35s_tail", "unposted_compute_bound", "unposted_egress_bound", "unposted_misc_bound",
               "old_month_storage_already_in_ledger", "unposted_hold", "historical_extra")},
            "unbooked_identified_v1_delta_usd": str(late), "shared_limit_usd": str(CAP), "cumulative_limit_usd": str(CUMULATIVE),
            "headroom_under_shared_cap_usd": str(eligible_shared), "headroom_under_cumulative_cap_usd": str(eligible_cumulative),
            "maximum_additional_reservation_usd": str(maximum), "proposed_reservation_usd": str(proposed),
            "shortfall_usd": str(max(D(0), proposed - maximum)), "fits": 0 < proposed <= maximum,
            "extra_authority_required": True, "launch_supported": False}


def signed_approval(envelope, public_key, expected_key_sha256):
    """Verify the external budget owner's Ed25519 signature; a v1 document or local declaration is insufficient."""
    require(sha256_hex(expected_key_sha256) and digest(public_key) == expected_key_sha256,
            "operator key must match the separately pinned trust anchor")
    m = envelope["payload"]
    sig = base64.b64decode(envelope["signature_ed25519_base64"], validate=True)
    require(len(sig) == 64, "invalid operator signature")
    from cryptography.hazmat.primitives.serialization import load_pem_public_key
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    key = load_pem_public_key(public_key.read_bytes())
    require(isinstance(key, Ed25519PublicKey), "expected operator Ed25519 public key")
    key.verify(sig, canonical(m))
    require(m["decision"] == "approve_one_fresh_v2_fixed200_after_failed_v1" and m["scope"] == "fixed 100+100 train families"
            and m["predecessor"] == V1 and m["run_id"] == V2 and m["new_namespace"] == V2_ROOT
            and m["prior_calls"] == 1 and m["max_new_calls"] == 3 and m["max_lifetime_calls"] == 4
            and m["max_new_workers"] == 2 and m["gpus_per_worker"] == 4 and m["ten_worker_authorized"] is False
            and m["automatic_retry"] is False and m["queues"] == FROZEN and m["prior_fresh_positions"] == 0
            and decimal(m["shared_limit_usd"]) == CAP and decimal(m["cumulative_limit_usd"]) == CUMULATIVE
            and all(sha256_hex(m[k]) for k in ("reviewed_v2_code_sha256", "reviewed_limits_sha256",
                        "corrected_review_sha256", "v1_billing_sha256", "v1_provider_sha256", "codec_manifest_sha256"))
            and m["predecessor_uuid"] == OLD_CAPTURE and utc(m["issued_utc"]) <= datetime.now(UTC),
            "signed authorization does not cover this separate v2 attempt")
    require(all(sha256_hex(m[k]) for k in ("restaged_alias_fix_proof_sha256", "refreshed_cumulative_headroom_sha256")),
            "missing corrected-path and current financial review evidence")
    return m


def codec_manifest(source):
    return {n: digest(source / n) for n in FILES}


def build_v2_codec(source, dest, approved_source_hashes, expected_manifest_sha256, limits):
    """Create an isolated readback/accounting copy. Never rewrite existing source, staging, or collection controls."""
    source = source.resolve(strict=True)
    require(codec_manifest(source) == approved_source_hashes and
            fingerprint(approved_source_hashes) == expected_manifest_sha256, "accounting source hash mismatch")
    dest = Path(dest)
    require(not dest.exists(), "v2 codec destination must be new")
    dest.mkdir()
    for name in FILES:
        data = (source / name).read_bytes()
        if name == "pilot_settlement.py":
            token = f'RUN = "{V1}"'.encode()
            require(data.count(token) == 1, "unexpected code identity binding")
            data = data.replace(token, f'RUN = "{V2}"'.encode())
            token = b'    ctl = record / "control"\n    vol, auth ='
            require(data.count(token) == 1, "unexpected v2 scope location")
            data = data.replace(token, b'    from pilot_budget_rollover import verify_v2_bundle\n'
                                b'    verify_v2_bundle(record, Path(__file__).resolve().parent)\n' + token)
        elif name == "pilot_limits.py":
            # Only the isolated postflight view gets the reviewed limits. No worker uses this file.
            data += b"\n\ndef priced_pilot():\n    return " + repr(limits).encode() + b"\n"
        path = dest / name
        with path.open("xb") as out:
            out.write(data)
        path.chmod(0o444)
    result = {"run_id": V2, "source_sha256": approved_source_hashes, "limits_sha256": fingerprint(limits),
              "rollover_guard_sha256": digest(Path(__file__)), "files": codec_manifest(dest)}
    (dest / "codec.json").write_bytes(canonical(result) + b"\n")
    (dest / "codec.json").chmod(0o444)
    return result


def target_limits_feasible(limits, reservation):
    """Reprice from enumerated function bounds, not a caller's total."""
    old = priced_pilot()
    durations = limits["hard_function_limits_seconds"]
    require(set(durations) == set(old["hard_function_limits_seconds"])
            and all(type(s) is int and 0 < s <= old["hard_function_limits_seconds"][k] for k, s in durations.items())
            and limits["rates"] == old["rates"] and limits["shard_volume_limit_gib_each"] == 16
            and limits["write_retention_days"] == 30 and limits["max_gpu_invocations"] == 3
            and limits["max_simultaneous_workers"] == 2 and limits["gpus_per_worker"] == 4
            and limits["startup_and_tail_per_call_s"] == old["startup_and_tail_per_call_s"], "unreviewed v2 topology or bounds")
    # Include the UUID read explicitly, as well as the published four-MiB journal / connector / whole get.
    bound = ((sum(durations.values()) + 3 * old["startup_and_tail_per_call_s"]) * RATE + 32 * VOLUME_RATE
             + D(32 * GIB + 4 * 2**20 + 1023 + FIRST_CONNECTOR_BYTES) * 5 * EGRESS_RATE / GIB
             + decimal(old["other_allowance_usd"]))
    require(bound <= reservation == decimal(limits["reservation_usd"]) <= CAP, "v2 reservation does not cover independently repriced exposure")
    return bound


def simulate_funding(record, data, export, envelope, public_key, key_hash, limits):
    """Return a proposed atomic parent-ledger image and isolated v2 accounting view IN MEMORY ONLY."""
    m = signed_approval(envelope, public_key, key_hash)
    amount = decimal(m["v2_reservation_usd"])
    require(fingerprint(limits) == m["reviewed_limits_sha256"], "v2 limits not signed")
    target_limits_feasible(limits, amount)
    if "fixed_200_envelope" in data:
        claim = data["fixed_200_envelope"]
        require(claim["approval_sha256"] == fingerprint(envelope) and claim["old_export_sha256"] == fingerprint(export)
                and set(data["reservations"]) == {OLD_HOLD, V2}
                and decimal(data["reservations"][V2]["estimated_usd"]) == amount
                and decimal(data["reservations"][OLD_HOLD]["estimated_usd"]) == decimal(claim["old_hold_usd"]),
                "conflicting or already consumed v2 claim")
        return copy.deepcopy(data), synthetic_view(data, amount)
    quote = plan(record, data, export, amount)
    require(quote["fits"], "insufficient shared/cumulative headroom")
    require(D(quote["unbooked_identified_v1_delta_usd"]) == 0, "book late v1 provider rows before reallocating")
    require(m["v1_billing_sha256"] == digest(record / "pilot-billing-settled.json")
            and m["v1_provider_sha256"] == fingerprint(export) and m["refreshed_cumulative_headroom_sha256"] == fingerprint(quote),
            "stale v1 or cumulative evidence in v2 authorization")
    age = (utc(m["issued_utc"]) - utc(export["as_of_utc"])).total_seconds()
    require(0 <= age <= 900, "scope decision needs a provider export less than fifteen minutes old")
    require(not any(r["run_id"] == V2 or r["run_id"].startswith(V2 + "-") for r in data["completed_runs"]),
            "previous v2 work cannot be claimed again")
    x = copy.deepcopy(data)
    x["reservations"][OLD_HOLD]["estimated_usd"] = quote["unposted_hold"]
    x["reservations"][V2] = {"stage": "stage_4", "estimated_usd": str(amount), "timeout_seconds": 0,
                             "reserved_at": m["issued_utc"], "purpose": "offline accounting simulation only"}
    x["fixed_200_envelope"] = {"v1_run": V1, "v2_run": V2, "approval_sha256": fingerprint(envelope),
                               "old_export_sha256": fingerprint(export), "old_hold_usd": quote["unposted_hold"],
                               "v2_reserved_usd": str(amount), "v1_billing_sha256": m["v1_billing_sha256"],
                               "historical_extra_usd":quote["historical_extra"]}
    return x, synthetic_view(x, amount)


def synthetic_view(parent, amount):
    """Only the new reservation is projected into the accounting adapter; never add this view to parent spend."""
    return {"experiment_id": EXPERIMENT, "cap_usd": float(CUMULATIVE), "spent_usd": 0.0, "storage_gib": 0.0,
            "completed_runs": [], "cap_approvals": [], "reservations": {V2: copy.deepcopy(parent["reservations"][V2])},
            "view_only": True, "parent_claim_sha256": fingerprint(parent["fixed_200_envelope"]), "view_reserved_usd": str(amount)}


def verify_v2_namespace(record, predecessor, envelope, trusted_key, key_hash, codec, exports=None):
    m = signed_approval(envelope, trusted_key, key_hash)
    require(record.name == V2_ROOT and predecessor.name == V1_ROOT and record.parent.resolve() == predecessor.parent.resolve()
            and record.resolve() == record and predecessor.resolve() == predecessor, "separate immutable sibling directories required")
    contract = read(codec / "codec.json")
    require(contract["run_id"] == V2 and codec_manifest(codec) == contract["files"]
            and contract["rollover_guard_sha256"] == digest(Path(__file__)) and contract["limits_sha256"] == m["reviewed_limits_sha256"]
            and fingerprint(contract) == m["codec_manifest_sha256"], "not the signed isolated v2 accounting codec")
    auth, operator = read(record / "pilot-authorization.json"), read(record / "operator-pilot-budget.json")
    vol, old = read(record / "control/volume.json"), read(predecessor / "pilot-billing-settled.json")
    require(digest(predecessor / "pilot-billing-settled.json") == m["v1_billing_sha256"]
            and auth["run_id"] == V2 and auth["full_wave_authorized"] is False and auth["queues"] == FROZEN
            and operator.get("run_id") == V2 and operator.get("rollover_approval_sha256") == fingerprint(envelope)
            and operator["ten_worker_approval"] is False and decimal(operator["limit_usd"]) == CAP
            and decimal(operator["new_cumulative_ceiling_usd"]) == CUMULATIVE
            and auth["operator_budget_sha256"] == digest(record / "operator-pilot-budget.json")
            and auth["code_sha256"] == m["reviewed_v2_code_sha256"] == read(record / "staging.json")["code_sha256"]
            and auth["review_sha256"] == digest(record / "independent-dry-review.json") == m["corrected_review_sha256"]
            and m["restaged_alias_fix_proof_sha256"] == digest(record / "alias-fix-proof.json")
            and fingerprint(auth["limits"]) == m["reviewed_limits_sha256"]
            and utc(m["issued_utc"]).timestamp() >= read(predecessor / "control/terminal-decision.json")["utc_unix"]
            and utc(m["issued_utc"]).timestamp() <= read(record / "control/submit.intent.json")["utc_unix"]
            and vol["name"] == V2.replace("batch001-", "glm53-batch001-", 1)
            and UUID(vol["capture_id"]).version == 4 and str(UUID(vol["capture_id"])) == vol["capture_id"]
            and vol["capture_id"] != old["capture_id"] and vol["id"].startswith("vo-") and vol["id"] != old["volume_id"],
            "v2 authorization, code, Volume or capture overlaps the predecessor")
    new_apps = {read(p)["app"] for p in (record / "control").glob("*/app.json")}
    require(new_apps.isdisjoint(old["app_ids"]), "reused v1 App")
    old_calls = {v["call_id"] for v in old["leases"].values()}
    old_leases = {v["ticket"]["lease_id"] for v in old["leases"].values()}
    calls = [read(p) for p in (record / "control").glob("*/*.call.json")]
    require(len({c["call"] for c in calls}) == len(calls) and len({c["lease_id"] for c in calls}) == len(calls)
            and all(c["run_id"] == V2 and c["call"] not in old_calls and c["lease_id"] not in old_leases
                and c["capture_id"] == vol["capture_id"] and c["volume_id"] == vol["id"] for c in calls)
            and len(calls) <= 3, "v1/v2 call alias or too many new calls")
    if exports is not None:
        require(exports["run_id"] == V2 and exports["capture_id"] == vol["capture_id"]
                and exports["volume_id"] == vol["id"]
                and not any(r["object_id"] in {*old["app_ids"], old["volume_id"]} for r in exports["billing_rows"]),
                "v1 charges cannot enter the v2 settlement")
    return m


def verify_v2_bundle(record, codec):
    """The isolated v2 module invokes this even when someone calls its postflight CLI directly."""
    files = {"PILOT_V2_APPROVAL", "PILOT_V2_TRUSTED_PUBLIC_KEY", "PILOT_V2_TRUSTED_KEY_SHA256"}
    require(all(os.environ.get(k) for k in files), "missing independent v2 scope/approval trust inputs")
    return verify_v2_namespace(record, record.parent / V1_ROOT, read(Path(os.environ["PILOT_V2_APPROVAL"])),
                               Path(os.environ["PILOT_V2_TRUSTED_PUBLIC_KEY"]), os.environ["PILOT_V2_TRUSTED_KEY_SHA256"], codec)


def reconcile_parent(parent, v1_record, latest_export, v2_view, v2_bill):
    """Aggregate verified positive deltas once, replacing child reservations instead of adding both budgets."""
    claim = parent["fixed_200_envelope"]
    baseline = parent.get("precursor_refresh", {}).get("rows", read(v1_record / "pilot-billing-settled.json")["provider_rows"])
    # The archived v1 settlement remains immutable; positive deltas get separate scoped adjustment IDs.
    base = copy.deepcopy(parent)
    base["completed_runs"] = [r for r in base["completed_runs"] if not r["run_id"].startswith(V1 + "-envelope-delta-")]
    exp = current_exposure(v1_record, base, latest_export)
    old, now = cumulative_rows(baseline), cumulative_rows(exp["rows"])
    require(all(k in now and now[k] >= v for k, v in old.items()), "late v1 bucket decreased across refresh")
    if "precursor_refresh" in parent:
        require(utc(latest_export["as_of_utc"]) >= utc(parent["precursor_refresh"]["as_of_utc"]), "older precursor refresh")
    require(v2_bill["run_id"] == V2 and v2_bill["capture_id"] != OLD_CAPTURE and v2_bill["volume_id"] != OLD_VOLUME
            and v2_view["fixed_200_accounting"]["statement_sha256"] == fingerprint(v2_bill)
            and v2_view["parent_claim_sha256"] == fingerprint(claim)
            and set(v2_view["reservations"]) <= {NEW_HOLD} and v2_view["view_only"] is True
            and decimal(v2_bill["original_reservation_usd"]) == decimal(claim["v2_reserved_usd"]), "foreign v2 financial view")
    child = v2_view["completed_runs"]
    require([r["run_id"] for r in child] == v2_bill["bookings"] and all(
            r["run_id"] == V2 or r["run_id"].startswith(V2 + "-posted-") for r in child), "foreign v2 bookings")
    require(utc(v2_bill["as_of_utc"]) >= utc(parent.get("v2_latest_as_of", v2_bill["as_of_utc"]))
            and decimal(v2_view["reservations"].get(NEW_HOLD, {}).get("estimated_usd", 0)) ==
            decimal(v2_bill["unposted_allowance_usd"])
            and decimal(v2_bill["published_total_usd"]) == sum((decimal(v) for v in v2_bill["published_by_category_usd"].values()),D(0)),
            "stale or changed v2 reservation or resource total")
    require(all(sum((decimal(r[k + "_usd"]) for r in child),D(0)) == decimal(v2_bill["published_by_category_usd"][k])
                for k in CATEGORIES), "unverified v2 billing categories")
    x = copy.deepcopy(parent)
    prev = {r["run_id"]: r for r in x["completed_runs"]}
    for r in child:
        if r["run_id"] in prev:
            require(prev[r["run_id"]] == r, "changed previously applied v2 charge")
        else:
            x["completed_runs"].append(copy.deepcopy(r))
            x["spent_usd"] = float(decimal(x["spent_usd"]) + sum((decimal(r[k + "_usd"]) for k in CATEGORIES),D(0)))
            x["storage_gib"] = float(decimal(x["storage_gib"]) + decimal(r["storage_gib"]))
    require({k for k in prev if k == V2 or k.startswith(V2 + "-posted-")} <= set(v2_bill["bookings"]), "stale child settlement")
    old_totals = charge_totals(baseline, OLD_VOLUME)
    delta = {k: exp["totals"][k] - old_totals[k] for k in CATEGORIES}
    amount = sum(delta.values())
    if amount:
        key = V1 + "-envelope-delta-" + fingerprint(exp["rows"])
        require(key not in prev, "duplicate v1 adjustment")
        x["completed_runs"].append({"run_id": key, "elapsed_seconds": float(delta["gpu"] / D(".005544")),
            "storage_gib": 0, "recorded_at": latest_export["as_of_utc"], **{k+"_usd":str(v) for k,v in delta.items()}})
        x["spent_usd"] = float(decimal(x["spent_usd"]) + amount)
    x["precursor_refresh"] = {"rows":exp["rows"], "as_of_utc":latest_export["as_of_utc"]}
    x["v2_latest_as_of"] = v2_bill["as_of_utc"]
    x["reservations"][OLD_HOLD]["estimated_usd"] = str(exp["unposted_hold"])
    x["reservations"].pop(V2, None)
    x["reservations"].pop(NEW_HOLD, None)
    x["reservations"].update(copy.deepcopy(v2_view["reservations"]))
    child_bound = (decimal(v2_bill["published_total_usd"]) + decimal(v2_bill["nominal_month_storage_usd"])
                   + decimal(v2_bill["unposted_allowance_usd"]))
    total = exp["posted"] + exp["unposted_hold"] + exp["old_month_storage_already_in_ledger"] + child_bound
    cumulative = (decimal(x["spent_usd"]) + decimal(x["storage_gib"]) * VOLUME_RATE + exp["historical_extra"]
                  + sum((decimal(r["estimated_usd"]) for r in x["reservations"].values()), D(0)))
    return x, {"v1_capture_id":OLD_CAPTURE, "v1_volume_id":OLD_VOLUME, "v1_provider_export_sha256":fingerprint(latest_export),
               "v1_provider_as_of_utc":latest_export["as_of_utc"],
               "v2_capture_id":v2_bill["capture_id"], "v2_as_of_statement_sha256":fingerprint(v2_bill),
               "precursor_cost_usd":str(exp["posted"]), "precursor_compute_usd":str(exp["posted_compute"]),
               "precursor_unposted_hold_usd":str(exp["unposted_hold"]), "v1_credit":0,
               "v2_posted_usd":v2_bill["published_total_usd"], "combined_posted_usd":str(exp["posted"]+decimal(v2_bill["published_total_usd"])),
               "shared_liabilities_usd":str(total), "cumulative_liabilities_usd":str(cumulative),
               "within_caps":total <= CAP and cumulative <= CUMULATIVE, "new_dispatch_authorized":False}


def combined_forecast(v2_record, v2_bill, finances):
    obs = read(v2_record / "verified-observations.json")
    forecast = read(v2_record / "step-5-projection.json")
    require(v2_record.name == V2_ROOT and v2_bill["settled"] is True and finances["within_caps"]
            and finances["v1_capture_id"] == OLD_CAPTURE and finances["v1_credit"] == 0
            and utc(finances["v1_provider_as_of_utc"]) >= utc(v2_bill["as_of_utc"])
            and finances["v2_capture_id"] == v2_bill["capture_id"] and finances["v2_as_of_statement_sha256"] == fingerprint(v2_bill)
            and decimal(finances["combined_posted_usd"]) == decimal(finances["precursor_cost_usd"]) + decimal(v2_bill["published_total_usd"])
            and obs["run_id"] == v2_bill["run_id"] == V2 and
            obs["evidence"]["capture_id"] == forecast["capture_id"] == v2_bill["capture_id"] != OLD_CAPTURE
            and obs["evidence"]["volume_id"] == v2_bill["volume_id"] != OLD_VOLUME
            and forecast["verified_observations_sha256"] == digest(v2_record / "verified-observations.json")
            and obs["billing_sha256"] == forecast["billing_sha256"] == digest(v2_record / "pilot-billing-latest.json")
            and v2_bill == read(v2_record / "pilot-billing-latest.json") and forecast["attempted_families"] == 200
            and obs["status"] == "qualified" and not obs["eligibility_failures"] and forecast["fresh_positions"] > 0,
            "cannot combine a partial, stale or foreign quote")
    positions = forecast["fresh_positions"]
    return {"v2_forecast":forecast, "precursor":finances, "credited_positions":positions, "credited_families":200,
            "paid_pilot_usd_per_million_including_failed_precursor":str(decimal(finances["combined_posted_usd"])*1_000_000/positions),
            "paid_compute_usd_per_million_including_failed_precursor":str((decimal(finances["precursor_compute_usd"])
                  + decimal(v2_bill["published_compute_usd"]))*1_000_000/positions),
            "forecast_basis":"Future marginal scenarios use v2 alone. The failed v1 charge is sunk and is included once in combined pilot economics.",
            "ten_worker_authorized":False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("v1_record", type=Path)
    p.add_argument("parent_ledger", type=Path)
    p.add_argument("provider_export", type=Path)
    p.add_argument("--proposed-usd")
    a = p.parse_args()
    print(json.dumps(plan(a.v1_record, read(a.parent_ledger), read(a.provider_export), a.proposed_usd), indent=2))


if __name__ == "__main__":
    main()
