"""Bind the operator's license decision and reopen only the original unspent budget."""

import fcntl
import json
import os
import subprocess
import tempfile
from decimal import Decimal as D

from authorize import APPROVAL, ENVELOPES, KEY, LEDGER
from prepare_input import RUN, digest, load, publish, verify

LOCK_COMMIT = "69b98a7e2aed12b07b13b740eea296aa7a17d1c9"
LOCK_SHA = "068727fbbd6ef8769e95cbd18f511e8f04ed92cfaa6c326366a470f2d4cbdb7c"
LOCK_PATH = "gpu/arm-a-trainer/pylock.toml"
REPO = RUN.parents[2]


def check_authorization():
    blocked=load(RUN/"dispatch-blocked.json")
    license_decision=load(RUN/"license-authorization.json")
    evidence=load(RUN/"gpu-environment/evidence.json")
    verify(license_decision["operator_response"]=="authorized." and license_decision["run_id"]==KEY and
           license_decision["capture_manifest_sha256"]==APPROVAL["manifest_sha256"] and
           blocked["lock_sha256"]==license_decision["lock_sha256"]==evidence["lock_sha256"]==LOCK_SHA and
           license_decision["accepted_package_findings"]==evidence["audit"]["license_violations"] and
           not evidence["audit"]["advisories"] and digest(RUN/"gpu-environment/pylock.toml")==LOCK_SHA and
           len(license_decision["accepted_package_findings"])==20, "License decision does not match the audited lock")


def check_active_funding():
    check_authorization()
    ledger=load(LEDGER);entry=ledger["reservations"][KEY];receipt=load(RUN/"funding-resumed.json")
    verify(ledger["cap_usd"]==2858 and entry==receipt["reservation"] and
           entry["approval_sha256"]==digest(RUN/"operator-approval.json") and
           entry["license_authorization_sha256"]==digest(RUN/"license-authorization.json") and
           D(entry["estimated_usd"])+D(receipt["prior_booked_usd"])==200 and entry["envelopes_usd"]==ENVELOPES,
           "Original budget was not restored exactly once")


def main():
    evidence=load(RUN/"gpu-environment/evidence.json");env=RUN/"gpu-environment";p=env/"pylock.toml"
    verify(subprocess.check_output(["git","-C",str(REPO),"show",LOCK_COMMIT+":"+LOCK_PATH])==p.read_bytes(),"Lock not from approved commit")
    publish(RUN/"license-authorization.json",{"run_id":KEY,"operator_response":"authorized.",
        "scope":"Single Arm A 10M training run and its fixed benchmarks under the existing $200 cap. License-policy exception for these exact pinned findings only.",
        "lock_commit":LOCK_COMMIT,"lock_path":LOCK_PATH,"lock_sha256":LOCK_SHA,"audit_evidence_sha256":digest(env/"evidence.json"),
        "capture_manifest_sha256":APPROVAL["manifest_sha256"],"accepted_package_findings":evidence["audit"]["license_violations"],
        "patched_setuptools":"84.1.0","additional_spending_authorized_usd":0,"global_license_policy_changed":False})
    check_authorization()
    with (LEDGER.parent/".qualification-budget.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        ledger=load(LEDGER)
        if KEY in ledger["reservations"]:
            check_active_funding()
            return
        hold=KEY+"-unposted"
        verify(hold in ledger["reservations"] and ledger["reservations"][hold]["timeout_seconds"]==0 and ledger["cap_usd"]==2858,"No settled prior reservation")
        paid=sum(D(v) for v in ledger[KEY+"-accounting"]["paid_resource_intervals"].values())
        entry={"estimated_usd":str(D(200)-paid),"purpose":"Remaining original Arm A budget after the license decision","timeout_seconds":0,
               "approval_sha256":digest(RUN/"operator-approval.json"),"license_authorization_sha256":digest(RUN/"license-authorization.json"),
               "envelopes_usd":ENVELOPES}
        receipt={"prior_booked_usd":str(paid),"replaced_nonexecutable_hold":ledger["reservations"][hold],
                 "reservation":entry,"cumulative_cap_usd":2858,"incremental_cap_usd":200}
        publish(RUN/"funding-resumed.json",receipt)
        ledger["reservations"].pop(hold)
        ledger["reservations"][KEY]=entry
        with tempfile.NamedTemporaryFile("w",dir=LEDGER.parent,delete=False) as out:
            json.dump(ledger,out,sort_keys=True,indent=2);out.write("\n");out.flush();os.fsync(out.fileno())
        os.replace(out.name,LEDGER)
        check_active_funding()
    print("One-run lock exception recorded. Previously booked $"+str(paid)+"; remaining reservation $"+entry["estimated_usd"]+"; total cap $200.")


if __name__=="__main__":
    main()
