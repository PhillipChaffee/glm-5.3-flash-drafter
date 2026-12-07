"""Reserve the incremental cap without reusing or releasing prior capture provisions."""

import fcntl
import json
import os
import tempfile
from datetime import UTC, datetime
from decimal import Decimal as D
from pathlib import Path

from prepare_input import RUN, digest, load, publish, verify

KEY = "batch001-arm-a-native-first-10m"
LEDGER = RUN.parent / "glm53-arm-a-combined-capture/budget.json"
APPROVAL = {
    "run_id": KEY,
    "operator_training": "approved. up to 200 is fine. /goal train the first drafter on the 10M",
    "operator_benchmarks": "train it then lmk how it performs on our benchmarks",
    "incremental_cap_usd": 200,
    "arm": "A", "exposures": 10000000, "additional_training_milestones": 0,
    "benchmark_split": "validation", "sealed_test": False, "new_training_capture": False,
    "manifest_sha256": "7f21901883af5ea8faa372e18e8e0c877bc19f32dcef314d2eef59a18a938aab",
    "scope": "Training, checkpoint verification and fixed validation benchmarks within one incremental cap.",
}
ENVELOPES = {"cpu_preflight": "1", "training_compute": "140", "benchmark_compute": "47",
             "checkpoint_storage_and_small_transfers": "9", "contingency": "3"}


def reconcile_funding_basis():
    prior_scope = RUN.parent / "glm53-batch001-fixed-clock-wave-01"
    provision = D(load(prior_scope / "funding.json")["previous_charge_snapshot"]["prior_history_provision_usd"])
    receipt = load(RUN / "funding.json")
    liabilities = D(load(prior_scope / "settlement.json")["cumulative_liabilities_usd"])
    verify(abs(liabilities - (D(receipt["prior_liabilities_usd"]) + provision)) < D("0.00000001"), "Prior liability reconciliation failed")
    publish(RUN / "funding-reconciliation.json", {"funding_sha256":digest(RUN/"funding.json"),
            "supersedes_fields":["prior_liabilities_usd","new_liabilities_including_full_reservation_usd"],
            "historical_charge_provision_usd":str(provision),"prior_liabilities_usd":str(liabilities),
            "with_full_incremental_cap_usd":str(liabilities+200),"within_cumulative_cap":liabilities+200 <= 2858,
            "source_sha256":digest(prior_scope/"settlement.json")})


def reserve():
    verify(sum(map(D, ENVELOPES.values())) == 200, "Subcaps do not sum to the approval")
    h = load(RUN / "inputs/handoff.json")
    verify(h["manifest_sha256"] == APPROVAL["manifest_sha256"], "Wrong training corpus")
    approve = RUN / "operator-approval.json"
    publish(approve, APPROVAL)
    with (LEDGER.parent / ".qualification-budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        l = load(LEDGER)
        if KEY in l["reservations"]:
            verify(l["reservations"][KEY]["approval_sha256"] == digest(approve) and
                   D(str(l["reservations"][KEY]["estimated_usd"])) == 200, "Reservation mismatch")
            reconcile_funding_basis()
            return
        verify(l["experiment_id"] == "glm53-arm-a-combined-capture" and l["cap_usd"] == 2658 and
               not any(KEY in str(row.get("run_id")) for row in l["completed_runs"]), "Unexpected ledger, recheck before dispatch")
        prev = digest(LEDGER)
        prior = D(str(l["spent_usd"])) + D(str(l["storage_gib"])) * D(".09")
        prior += sum(D(str(x["estimated_usd"])) for x in l["reservations"].values())
        verify(prior <= 2658, "Prior obligations already exceed their cap")
        stamp = datetime.now(UTC).isoformat()
        # Raising by $200 preserves the headroom assigned to the completed capture.
        l["cap_usd"] = 2858
        l["cap_approvals"].append({"previous_cap_usd":2658, "new_cap_usd":2858, "approved_at":stamp,
                                   "reason":f"First native 10M training and validation; incremental ceiling $200; authorization {digest(approve)}"})
        entry = {"estimated_usd": "200", "reserved_at": stamp, "timeout_seconds": 0,
                 "purpose": "Separate training and validation budget; dispatch only under per-call envelopes.",
                 "approval_sha256": digest(approve), "envelopes_usd": ENVELOPES}
        l["reservations"][KEY] = entry
        publish(RUN / "funding.json", {"approval_sha256":digest(approve), "prior_ledger_sha256":prev, "prior_liabilities_usd":str(prior),
                "new_liabilities_including_full_reservation_usd":str(prior+200), "previous_cap_usd":2658, "cumulative_cap_usd":2858,
                "reservation":entry, "provider_rates_usd_second":{"H200":"0.001386","core":"0.0000131","GiB":"0.00000222"},
                "storage_usd_gib_month":"0.09", "egress_usd_gib":"0.04", "source":"https://modal.com/pricing"})
        with tempfile.NamedTemporaryFile("w", dir=LEDGER.parent, delete=False) as out:
            json.dump(l,out,sort_keys=True,indent=2);out.write("\n");out.flush();os.fsync(out.fileno())
        os.replace(out.name, LEDGER)
        verify(load(LEDGER)["reservations"][KEY] == entry, "Reservation failed readback")
        reconcile_funding_basis()
        print("Reserved $200 additional; preflight $1, train $140, benchmarks $47, storage and transfer $9, contingency $3.")


if __name__ == "__main__":
    reserve()
