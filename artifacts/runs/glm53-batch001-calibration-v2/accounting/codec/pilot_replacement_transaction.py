"""Locked local budget transactions for the operator-approved fixed-200 replacement. No provider client."""

import argparse
import ast
import copy
import fcntl
import hashlib
import json
import os
from datetime import UTC, datetime
from decimal import Decimal as D
from pathlib import Path
from uuid import UUID

import pilot_budget_rollover as roll
from pilot_limits import RATE, VOLUME_RATE
from pilot_settlement import charge_category, decimal, digest, fingerprint, publish, read, require, utc

CPU = "glm53-first200-readonly-target-cpu-v1"
CPU_HOLD = CPU + "-unposted-charges"
CPU_CAP, GPU_CAP = D(".05"), D("106.30")
TIMES = {"shard0-prove-recovery": 1800, "shard0-resume": 7025, "shard1-collect": 7025}
QA = "2fd4c26682919d4d467a48360233d4131d3cc76f7a1f401c116942a6558f2475"
VOTE = "6a3ff85b3eb21ce1f30544610fd6745e866a8fda0228641da291706ccc6adc71"
FIX = "f00c70920f88158a3098a019098b8e821582b0da"
ENGINE = "a2bd626647380c7c4a2f182e72f0e92b8c40794f087f8b5f41814f8bc9f9df41"
PROBE = "6b5706ddabcc711ce30589b476a53d0c1c51b0c684e1abf1802291ca4effdd3c"
PROBE_LAUNCHER = "8d2e8a4f96ea829d7f1600b5b209ffa956b6bc76d3814df6cf63ad99533d6130"
WEIGHTS = "vo-Ui9FEDKtK5wwSZi6rhqj5V"
VOLUME = "glm53-batch001-first200-native-calibration-v2"
IMAGE = "im-fCBjQGbNaxANP6uXkwNCfE"
HERE = Path(__file__).resolve().parent
STATE = "fixed_200_replacement"
ACTIVE = {CPU, CPU_HOLD, roll.OLD_HOLD, roll.V2, roll.NEW_HOLD}


def pair(v2, ledger):
    require(v2.name == roll.V2_ROOT and ledger.name == "budget.json" and
            ledger.parent == v2.parent / "glm53-arm-a-combined-capture" and ledger.is_file()
            and v2.resolve() == v2 and ledger.resolve() == ledger and v2.is_dir(),
            "expected separate v1/v2 directories and the parent experiment ledger")
    return v2.parent / roll.V1_ROOT


def approval(v1, v2, data):
    for root in (v1, v2):
        require(digest(root/"replacement-scope.json") == QA and digest(root/"operator-pilot-budget.json") == VOTE,
                "original Q&A or original operator vote bytes differ")
    vote = read(v1/"operator-pilot-budget.json")
    require(data["experiment_id"] == roll.EXPERIMENT and decimal(data["cap_usd"]) == roll.CUMULATIVE
            and any(decimal(x["new_cap_usd"]) == roll.CUMULATIVE and x["reason"] == vote["authorization_reference"]
                    for x in data["cap_approvals"]), "ledger does not corroborate the operator's original cap vote")
    return read(v1/"replacement-scope.json")


def provider_scope(v1, v2, provider, data):
    now = datetime.now(UTC)
    asof, start, end = (utc(provider[k]) for k in ("as_of_utc","period_start_utc","period_end_utc"))
    require(provider["source"] == "modal-billing-report" and 0 <= (now-asof).total_seconds() <= 900
            and start <= utc(read(v1/"pilot-billing-settled.json")["period_start_utc"]) and asof <= end
            and all(t.minute == t.second == t.microsecond == 0 for t in (start,end)),
            "need a fresh cumulative hourly provider export since December 2 UTC")
    require(all(provider.get(k,v)==v for k,v in (("run_id",roll.V1),("volume_id",roll.OLD_VOLUME),
            ("capture_id",roll.OLD_CAPTURE))), "provider export identifies another predecessor")
    auth = read(v1/"pilot-authorization.json")
    historic_apps = {x["object_id"] for x in auth["scoped_prior_charge_rows"]}
    historical = auth["historical_volume_exposure"]
    known = historic_apps | set(historical["volume_ids"])
    baseline = auth["scoped_prior_charge_rows"] + historical["provider_rows"]
    prior_rows=data.get(STATE,{}).get("history_rows",baseline)
    observed = [x for x in provider["billing_rows"] if x["object_id"] in known]
    if not observed:
        # A v1-only export is allowed only with a separate current historical ledger/Volume recheck.
        hpath=v2/"historical-headroom.json"
        h=read(hpath)
        require(h["source"]=="modal-billing-report" and 0 <= (now-utc(h["as_of_utc"])).total_seconds()<=900
                and utc(h["period_start_utc"])<=utc("2026-12-02T00:00:00+00:00") and utc(h["as_of_utc"])<=utc(h["period_end_utc"])
                and set(h["queried_object_ids"])==known,"missing fresh prior App/Volume coverage")
        observed=[x for x in h["billing_rows"] if x["object_id"] in known]
        start=min(start,utc(h["period_start_utc"]));asof=max(asof,utc(h["as_of_utc"]))
    else:
        require(start<=utc("2026-12-02T00:00:00+00:00"),"historical report starts too late")
    previous = roll.cumulative_rows(prior_rows)
    final = roll.cumulative_rows(observed)
    require(all(k in final and final[k] >= v for k,v in previous.items()), "historical billing coverage regressed")
    for x in observed:
        require(start <= roll.bucket(x)[1] <= asof and x.get("environment",x.get("environment_name"))=="main",
                "foreign historical billing row")
    base_totals = roll.cumulative_rows(baseline)
    # Old Volume rows were explicitly outside earlier ledger spend, unlike historical App rows.
    hist_posted = sum(final.values(),D(0)) - sum((v for (oid,_,_),v in base_totals.items() if oid in historic_apps),D(0))
    residual = max(D(0), decimal(historical["historical_transfer_bound"]) - sum(
        (decimal(x["cost"]) for x in observed if x["object_id"] in historical["volume_ids"]
         and charge_category(x["resource"],True) == "egress"),D(0)))
    # Use historical booking entries; subtracting child bytes from a floating aggregate can drift after import.
    legacy_gib=sum((decimal(x["storage_gib"]) for x in data["completed_runs"]
                    if not x["run_id"].startswith((roll.V1,roll.V2,CPU))),D(0))
    legacy_month = legacy_gib * VOLUME_RATE
    gap = max(D(0),decimal(historical["logical_storage_by_month"])-legacy_month)
    old = dict(provider,run_id=roll.V1,volume_id=roll.OLD_VOLUME,capture_id=roll.OLD_CAPTURE)
    exp = roll.current_exposure(v1,data,old)
    return old,exp,observed,hist_posted+residual+gap


def monotone_delta(before, after):
    prev,new = roll.cumulative_rows(before),roll.cumulative_rows(after)
    require(all(k in new and new[k] >= v for k,v in prev.items()), "provider removed or reduced a billed bucket")
    return {k:v-prev.get(k,D(0)) for k,v in new.items() if v>prev.get(k,D(0))}


def book(data, prefix, previous, rows, volume, asof):
    change = monotone_delta(previous, rows)
    if not change:
        return
    amounts = dict.fromkeys(roll.CATEGORIES,D(0))
    for (oid,_,kind),value in change.items():
        amounts[charge_category(kind,oid==volume)] += value
    run = prefix + "-" + fingerprint(sorted(rows,key=roll.bucket))
    require(run not in {x["run_id"] for x in data["completed_runs"]}, "provider delta already recorded under conflicting state")
    data["completed_runs"].append({"run_id":run,"elapsed_seconds":0.0,"storage_gib":0,"recorded_at":asof,
                                  **{k+"_usd":str(v) for k,v in amounts.items()}})
    data["spent_usd"] = float(decimal(data["spent_usd"]) + sum(amounts.values(),D(0)))


def hold(data, name, amount, stamp, purpose):
    if amount>0:
        first = data["reservations"].get(name,{}).get("reserved_at",stamp)
        data["reservations"][name] = {"stage":"stage_4","estimated_usd":str(amount),"timeout_seconds":0,
                                      "reserved_at":first,"purpose":purpose}
    else:
        data["reservations"].pop(name,None)


def checked_sources(host, bindings):
    require(isinstance(bindings,dict) and bindings, "missing reviewed source manifest")
    for name,h in bindings.items():
        p = host/name
        require(Path(name).as_posix()==name and not Path(name).is_absolute() and ".." not in Path(name).parts
                and p.is_file() and digest(p)==h, f"reviewed source changed: {name}")


def cpu_preflight(host):
    """Bind the actual CPU adapter bytes and assert the one-call decorator from its syntax tree."""
    src = host/"run_mount_probe.py"
    require(digest(src)==PROBE_LAUNCHER and digest(host/"mount_probe.py")==PROBE and
            digest(host/"frozen-weight-fix/gpu/modal_workers/calibration_engine.py")==ENGINE, "wrong CPU probe or corrected mount code")
    code=ast.parse(src.read_bytes())
    calls = [n for n in ast.walk(code) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    decorators=[n for n in calls if n.func.attr=="function"]
    require(len(decorators)==1 and sum(n.func.attr=="spawn" for n in calls)==1, "CPU probe must have one declaration and one input")
    args = {k.arg:k.value for k in decorators[0].keywords}
    expected = {"gpu":None,"cpu":(1,1),"memory":(4096,4096),"timeout":120,"startup_timeout":120,"max_containers":1,
                "min_containers":0,"buffer_containers":0,"retries":0,"single_use_containers":True}
    require(all(ast.literal_eval(args[k])==v for k,v in expected.items()) and ast.unparse(args["volumes"])=="{'/weights': w.read_only()}",
            "CPU resources, time, retry count or read-only mount differs")
    require(ast.literal_eval(next(n.value for n in code.body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="COMMIT"))==FIX, "wrong verified mount commit")
    priced=D(275)*(D(".0000131")+4*D(".00000222"))+D(".01")
    require(priced<=CPU_CAP,"CPU probe exceeds allowance")
    return {"worker_sha256":PROBE,"source_commit":FIX,"engine_sha256":ENGINE,"launcher_sha256":digest(src),
            "gpu":False,"timeout_seconds":120,"max_cost_usd":str(priced)}


def cpu_actual(v2, host, provider, state):
    f=v2/"read-only-target-probe"
    intent, app, call = (read(f/n) for n in ("intent.json","app.json","call.json"))
    fact = state["cpu_probe"]
    require(cpu_preflight(host)==fact and intent["source_commit"]==FIX and intent["approval_sha256"]==QA
            and intent["volume_readonly"] is True and intent["target_image"]==IMAGE and decimal(intent["allowance_usd"])==CPU_CAP
            and decimal(intent["max_compute_plus_transfer_usd"])==decimal(fact["max_cost_usd"])
            and app["weights"]==WEIGHTS and call["app"]==app["app"] and call["call"].startswith("fc-"), "unbound CPU input")
    matched=[r for r in provider["apps"] if r.get("description")==CPU or r["app_id"]==app["app"]]
    require(len(matched)==1 and matched[0]["app_id"]==app["app"] and matched[0]["description"]==CPU and
            matched[0]["state"]=="stopped" and int(matched[0]["tasks"])==0, "CPU provider App not uniquely stopped")
    rows=[r for r in provider["billing_rows"] if r["object_id"]==app["app"] or r.get("description")==CPU]
    require(all(r["object_id"]==app["app"] and r["description"]==CPU and r.get("environment",r.get("environment_name"))=="main"
                and utc(provider["period_start_utc"])<=roll.bucket(r)[1]<=utc(provider["as_of_utc"]) for r in rows),
            "unexpected CPU App billing object")
    require(state.get("cpu_identity",[app["app"],call["call"]])==[app["app"],call["call"]], "CPU call changed")
    actual=sum((decimal(r["cost"]) for r in rows),D(0))
    resources={r["resource"] for r in rows if decimal(r["cost"])>0}
    evidence={"app":app["app"],"call":call["call"],"posted_usd":str(actual),"provider_stopped":True,
              "resources":sorted(resources),"passed":False,"proof_sha256":None}
    p=f/"mounted-target.json"
    if p.is_file() and (f/"closed.json").is_file():
        res,closed=read(p),read(f/"closed.json")
        names={"chat_template.jinja","tokenizer.json","tokenizer_config.json","config.json","generation_config.json",
               "processor_config.json","model.safetensors.index.json"}
        pins=read(v2.parent/roll.V1_ROOT/"pilot-billing-settled.json")["leases"][roll.FIRST]["ticket"]["assets"].copy()
        pins.update({"chat_template.jinja":"0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5",
                     "model.safetensors.index.json":"3c3f40366a53c3fd7974b4eab7881a365a98c2a4329150befebab99fe7c18b05"})
        evidence["passed"]=(closed.get("returned") is True and closed.get("call")==res.get("call")==call["call"]
           and res.get("verified_target") is True and res.get("gpu_requested") is False and res.get("target_volume")==WEIGHTS
           and res.get("source_commit")==FIX and res.get("source_sha256")==ENGINE and res.get("weight_shards_verified")==62
           and res.get("no_model_implementation_imported") is True and res.get("no_torch_imported") is True and bool(res.get("input"))
           and 0 <= res["finished_unix"]-res["started_unix"] <=120 and set(res["routes"])==names
           and all(route["under_resolved_target"] is True and route["sha256"]==pins[k] for k,route in res["routes"].items()))
        evidence["proof_sha256"]=digest(p)
    evidence["financially_ready"]={"CPU","Memory"}<=resources<= {"CPU","Memory","Network Egress"} and actual<=CPU_CAP
    return rows,evidence


def stage_inputs(v2, host):
    stage, review = read(v2/"staging.json"),read(v2/"independent-dry-review.json")
    limits=stage["limits"]
    require(stage["commit"]==review["commit"]==FIX and stage["code_sha256"]==review["code_sha256"]
            and roll.sha256_hex(stage["code_sha256"]) and stage["native_recipe_sha256"]==review["native_recipe_sha256"]
            == "129953330b7efd2a875408e468305d30b4fbe9ac1d651878e8590beaae92e886"
            and stage["queues"]==review["queues"]==roll.FROZEN and stage["pilot_submit"] is False and review["passed"] is True
            and review["full_wave_approved"] is False and limits["hard_function_limits_seconds"]==TIMES
            and decimal(limits["reservation_usd"])==GPU_CAP and decimal(limits["proposed_hard_cap_usd"])==roll.CAP,
            "v2 staged commit, limits or independent review differ")
    bound=roll.target_limits_feasible(limits,GPU_CAP)
    require(decimal(limits["compute_ceiling_usd"])==(sum(TIMES.values())+465)*RATE
            and abs(decimal(limits["conservative_bound_usd"])-bound)<D(".000001"),"v2 declared price differs from independent bound")
    for i,h in roll.FROZEN.items():
        require(digest(host/"pilot-queues"/f"shard-{int(i):02d}.json")==h, "wrong staged queue bytes")
    require(digest(host/"pilot-code/gpu/modal_workers/calibration_engine.py")==ENGINE,"staged GPU mount fix differs from CPU proof")
    # The launcher recomputes its combined code identity before every paid phase. Pin all staged modules here, too.
    staged={p.relative_to(host/"pilot-code").as_posix():digest(p) for p in (host/"pilot-code").rglob("*.py")}
    sources=dict(staged)
    for name in ("pilot_limits.py","pilot_remote.py","pilot_controller.py","pilot_reservation.py","env_pilot.py","pilot_receipts.py",
                 "pilot_recovery_gate.py","execute_funded_pilot.py","pilot_prior_costs.py","check_first_connector.py"):
        sources[name]=digest(host/name)
    for name in ("cap_contract.py","cap_launch.py"):
        sources["support/"+name]=digest(host/"live-driver"/name)
    sources["weight-evidence"]=digest(host/"evidence/target-weight-metadata.json")
    require(fingerprint(sources)==stage["code_sha256"],"paid source identity differs from independent review or staging")
    require("glm53-batch001-calibration-v2" in (host/"pilot_controller.py").read_text() and
            f'RUN="{roll.V2}"' in (host/"pilot_controller.py").read_text() and f'VOLUME="{VOLUME}"' in (host/"pilot_controller.py").read_text(),
            "v2 issuer/worker namespace is not frozen")
    if "cpu_mount_sha256" in review:
        require(review["cpu_mount_sha256"]==digest(v2/"read-only-target-probe/mounted-target.json"),"review names wrong CPU proof")
    return {"commit":FIX,"code_sha256":stage["code_sha256"],"queues":roll.FROZEN,"limits":limits,"bound_usd":str(bound),
            "review_sha256":digest(v2/"independent-dry-review.json"),"staging_sha256":digest(v2/"staging.json"),
            "source_sha256":sources,"staged_python_sha256":fingerprint(staged)}


def codec_bytes(limits):
    """Deterministic, no signer or remote import; use a separate directory for the v2 postflight."""
    files={name:(HERE/name).read_bytes() for name in roll.FILES}
    s=files["pilot_settlement.py"]
    for old,new in [(f'RUN = "{roll.V1}"',f'RUN = "{roll.V2}"'),
        ('    ctl = record / "control"\n    vol, auth =','    from pilot_replacement_transaction import verify_live_scope\n'
         '    verify_live_scope(record, Path(__file__).resolve().parent)\n    ctl = record / "control"\n    vol, auth ='),
        ('read(record / "pilot-authorization.json")["ledger_sha256"], digest(ledger)',
         'read(record / "funding-handoff.json")["initial_view_sha256"], digest(ledger)')]:
        require(s.count(old.encode())==1,"unexpected accounting source; review codec again")
        s=s.replace(old.encode(),new.encode())
    files["pilot_settlement.py"]=s
    files["pilot_limits.py"]+=b"\n\ndef priced_pilot():\n    return "+repr(limits).encode()+b"\n"
    files["pilot_replacement_transaction.py"]=Path(__file__).read_bytes()
    files["pilot_budget_rollover.py"]=(HERE/"pilot_budget_rollover.py").read_bytes()
    return files


def make_codec(v2,limits,apply):
    codec=v2/"accounting/codec"
    files=codec_bytes(limits)
    if not apply:
        return {n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
    codec.mkdir(parents=True,exist_ok=True)
    require(not any(p.name not in files for p in codec.iterdir()), "unexpected v2 codec file")
    for name,body in files.items():
        path=codec/name
        if not path.exists():
            # Hard-link publication avoids exposing a partially written module after a crash.
            from tempfile import NamedTemporaryFile
            with NamedTemporaryFile(dir=codec.parent,delete=False) as f:
                f.write(body);f.flush();os.fsync(f.fileno());tmp=Path(f.name)
            try:
                os.link(tmp,path)
            finally:
                tmp.unlink(missing_ok=True)
        require(path.is_file() and not path.is_symlink() and digest(path)==hashlib.sha256(body).hexdigest(), "conflicting v2 codec")
    return {n:hashlib.sha256(b).hexdigest() for n,b in files.items()}


def verify_live_scope(v2,codec):
    v2=v2.resolve(strict=True)
    ledger=v2.parent/"glm53-arm-a-combined-capture/budget.json"
    v1=pair(v2,ledger)
    data=read(ledger)
    approval(v1,v2,data)
    state=data[STATE]
    claim=state["funded"]
    require(claim["run_id"]==roll.V2 and claim["qa_sha256"]==QA and codec==v2/"accounting/codec"
            and all(digest(codec/n)==h for n,h in claim["codec"].items()), "foreign or changed v2 codec")
    auth=read(v2/"pilot-authorization.json")
    handoff=read(v2/"funding-handoff.json")
    require(handoff==claim["handoff"] and auth["funding_receipt_sha256"]==digest(v2/"funding-handoff.json")
            and auth["run_id"]==roll.V2 and auth["code_sha256"]==claim["stage"]["code_sha256"] and
            auth["queues"]==roll.FROZEN and auth["limits"]==claim["stage"]["limits"] and
            auth["replacement_scope_sha256"]==QA and auth["cpu_mount_sha256"]==claim["cpu_proof_sha256"] and
            digest(v2/"independent-dry-review.json")==auth["review_sha256"]==claim["stage"]["review_sha256"]
            and digest(v2/"staging.json")==claim["stage"]["staging_sha256"]
            and digest(v2/"read-only-target-probe/mounted-target.json")==claim["cpu_proof_sha256"], "broken v2 funding chain")
    vol=read(v2/"control/volume.json")
    old=read(v1/"pilot-billing-settled.json")
    require(vol["name"]==VOLUME and vol["id"].startswith("vo-") and vol["id"] not in (roll.OLD_VOLUME,WEIGHTS)
            and UUID(vol["capture_id"]).version==4 and str(UUID(vol["capture_id"]))==vol["capture_id"]!=roll.OLD_CAPTURE,
            "v2 capture/Volume alias")
    calls=[read(p) for p in (v2/"control").glob("*/*.call.json")]
    disallowed={old["leases"][roll.FIRST]["call_id"],state["cpu_identity"][1]}
    require(len(calls)<=3 and len({c["call"] for c in calls})==len(calls) and
            all(c["run_id"]==roll.V2 and c["capture_id"]==vol["capture_id"] and c["volume_id"]==vol["id"]
                and c["call"] not in disallowed and c["app_id"] not in {*old["app_ids"],state["cpu_identity"][0]} for c in calls),
            "old input or too many replacement calls")


def totals(data,exp,history_extra,state):
    cpu_paid=decimal(state.get("cpu_actual",{}).get("posted_usd",0))
    cpu_rem=sum((decimal(data["reservations"].get(n,{}).get("estimated_usd",0)) for n in (CPU,CPU_HOLD)),D(0))
    gpu_rows=[x for x in data["completed_runs"] if x["run_id"]==roll.V2 or x["run_id"].startswith(roll.V2+"-posted-")]
    v2_paid=sum((decimal(x[k+"_usd"]) for x in gpu_rows for k in roll.CATEGORIES),D(0))
    v2_storage=sum((decimal(x["storage_gib"])*VOLUME_RATE for x in gpu_rows),D(0))
    holds=data["reservations"]
    shared=(exp["posted"]+exp["old_month_storage_already_in_ledger"]+cpu_paid+cpu_rem+v2_paid+v2_storage+
            sum((decimal(holds.get(n,{}).get("estimated_usd",0)) for n in (roll.OLD_HOLD,roll.V2,roll.NEW_HOLD)),D(0)))
    cumulative=(decimal(data["spent_usd"])+decimal(data["storage_gib"])*VOLUME_RATE+history_extra+
                sum((decimal(i["estimated_usd"]) for i in holds.values()),D(0)))
    return {"shared_liabilities_usd":str(shared),"shared_headroom_usd":str(roll.CAP-shared),
            "cumulative_liabilities_usd":str(cumulative),"cumulative_headroom_usd":str(roll.CUMULATIVE-cumulative),
            "within_caps":shared<=roll.CAP and cumulative<=roll.CUMULATIVE}


def materialize(v2,state):
    acct=v2/"accounting"
    acct.mkdir(exist_ok=True)
    if "funded" in state:
        claim=state["funded"]
        view=acct/"view.json"
        if not view.exists():
            require(not (v2/"control").exists() and not state.get("v2_bookings"),"cannot recreate an active or settled child view")
            publish(view,claim["initial_view"],immutable=True)
        else:
            x=read(view)
            require(x.get("parent_claim_sha256")==claim["binding"] and (
                "fixed_200_accounting" in x or x==claim["initial_view"]), "foreign child view")
        publish(v2/"funding-handoff.json",claim["handoff"],immutable=True)
    publish(acct/"transaction-status.json",state["last_result"])
    if "combined_finance" in state:
        publish(acct/"combined-finance.json",state["combined_finance"])
        # A late statement invalidates any quote that refers to an older v2 bill.
        existing=v2/"step-5-combined.json"
        if state.get("combined_quote"):
            publish(existing,state["combined_quote"])
        elif existing.exists():
            existing.replace(acct/("obsolete-combined-"+digest(existing)+".json"))


def transaction(mode,v2,ledger,host,provider_path,*,apply=False,cpu_receipt=None):
    v2,ledger,host=(Path(p).absolute() for p in (v2,ledger,host))
    v2,ledger,host=v2.resolve(strict=True),ledger.resolve(strict=True),host.resolve(strict=True)
    v1=pair(v2,ledger)
    from contextlib import nullcontext
    with ((ledger.parent/".qualification-budget.lock").open("a") if apply else nullcontext()) as guard:
        if apply:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inputs=set(p for p in (Path(provider_path),v2/"historical-headroom.json",v2/"staging.json",v2/"independent-dry-review.json",
            Path(cpu_receipt) if cpu_receipt else v2/"read-only-target-probe/billing.json",
            v2/"read-only-target-probe/mounted-target.json",v1/"replacement-scope.json",v2/"replacement-scope.json",
            v1/"pilot-billing-settled.json") if p.is_file())
        hashes={p:digest(p) for p in inputs}
        data=read(ledger)
        qa=approval(v1,v2,data)
        exp_data=read(provider_path)
        require(utc(exp_data["as_of_utc"])>=utc(qa["utc"]), "provider snapshot predates replacement approval")
        old,exp,hrows,history_extra=provider_scope(v1,v2,exp_data,data)
        stamp=exp_data["as_of_utc"]
        st=data.get(STATE)
        if st is None:
            require(mode in {"reserve-cpu","fund-v2","settle-cpu"} and "fixed_200_envelope" not in data and roll.OLD_HOLD in data["reservations"]
                    and decimal(data["reservations"][roll.OLD_HOLD]["estimated_usd"])==decimal(exp["bill"]["unposted_allowance_usd"])
                    and not any(k in data["reservations"] for k in ACTIVE-{roll.OLD_HOLD})
                    and not (v2/"control").exists() and not (v2/"pilot-authorization.json").exists(), "conflicting initial budget state")
            st=data[STATE]={"qa_sha256":QA,"v1_billing_sha256":digest(v1/"pilot-billing-settled.json"),
                            "owned_hold_snapshot":{}, "cpu_probe":cpu_preflight(host),"v1_rows":exp["bill"]["provider_rows"],
                            "cpu_reserved":True}
            hold(data,CPU,CPU_CAP,stamp,"approved CPU check carved from v1 envelope")
        else:
            require(st["qa_sha256"]==QA and st["v1_billing_sha256"]==digest(v1/"pilot-billing-settled.json") and
                    st["owned_hold_snapshot"]=={k:v for k,v in data["reservations"].items() if k in ACTIVE}
                    and utc(stamp)>=utc(st["last_as_of_utc"]), "budget hold changed externally or export regressed")
        book(data,roll.V1+"-envelope-delta",st["v1_rows"],exp["rows"],roll.OLD_VOLUME,stamp)
        st.update(v1_rows=exp["rows"],history_rows=hrows,last_as_of_utc=stamp)
        hold(data,roll.OLD_HOLD,exp["unposted_hold"],stamp,"failed v1 pending charges only")
        if mode=="reserve-cpu":
            if "cpu_reserved" not in st:
                hold(data,CPU,CPU_CAP,stamp,"approved single zero-GPU 120-second read-only probe")
                st["cpu_reserved"]=True
        else:
            require(st.get("cpu_reserved"),"reserve the CPU test first")
            receipt=Path(cpu_receipt) if cpu_receipt else v2/"read-only-target-probe/billing.json"
            require(receipt.resolve(strict=True)==v2/"read-only-target-probe/billing.json", "wrong CPU billing receipt location")
            cpu=read(receipt)
            ct=utc(cpu["as_of_utc"])
            require(cpu["source"]=="modal-billing-report" and 0 <= (datetime.now(UTC)-ct).total_seconds()<=900
                    and cpu["scope"]=="read-only CPU mount check only, part of same $108 pilot envelope"
                    and cpu["no_gpu"] is True and decimal(cpu["conservative_cpu_allowance_usd"])==CPU_CAP,
                    "wrong or stale CPU statement")
            rows, actual=cpu_actual(v2,host,cpu,st)
            require(cpu["app"]==actual["app"] and cpu["call"]==actual["call"] and decimal(cpu["published_total_usd"])==
                    decimal(actual["posted_usd"]),"CPU receipt totals or ids differ")
            actual["financially_ready"]=actual["financially_ready"] or (set(actual["resources"])<={"CPU","Memory","Network Egress"}
                                                                       and decimal(actual["posted_usd"])<=CPU_CAP)
            workspace_cpu=[r for r in exp_data["billing_rows"] if r["object_id"]==actual["app"] or r.get("description")==CPU]
            if workspace_cpu:
                require(roll.cumulative_rows(workspace_cpu)==roll.cumulative_rows(rows),"refresh CPU receipt; workspace snapshot has different charges")
            # Zero published rows are not a zero final bill: all five cents remain held.
            book(data,CPU+"-posted",st.get("cpu_rows",[]),rows,None,stamp)
            st.update(cpu_rows=rows,cpu_actual=actual,cpu_identity=[actual["app"],actual["call"]])
            data["reservations"].pop(CPU,None)
            hold(data,CPU_HOLD,max(D(0),CPU_CAP-decimal(actual["posted_usd"])),stamp,"unposted CPU and transfer only")
        if mode=="fund-v2":
            require(st["cpu_actual"]["passed"] and st["cpu_actual"]["financially_ready"],"failed CPU proof or unbounded CPU charges")
            stage=stage_inputs(v2,host)
            if "funded" not in st:
                old_pool=decimal(exp["bill"]["unposted_allowance_usd"])
                require(exp["unposted_hold"]+GPU_CAP+CPU_CAP+sum(exp["delta"].values(),D(0))<=old_pool,
                        "requested transfer exceeds the held v1 envelope")
                require(not (v2/"control").exists() and not (v2/"pilot-authorization.json").exists()
                        and not (v2/"funding-handoff.json").exists() and not (v2/"pilot-billing-latest.json").exists()
                        and not (v2/"accounting/view.json").exists() and not any(r["run_id"].startswith(roll.V2) for r in data["completed_runs"])
                        and not any(r["description"].startswith(roll.V2+"-") or int(r.get("tasks") or 0)>0 for r in exp_data["apps"])
                        and not any(r.get("description","").startswith(roll.V2+"-") or r.get("description")==VOLUME for r in exp_data["billing_rows"]),
                        "pre-existing v2 work, active task or conflicting funding intent")
                hold(data,roll.V2,GPU_CAP,stamp,"approved replacement only; hard function limits in reviewed staging")
                require(totals(data,exp,history_extra,st)["within_caps"],"new v2 reservation exceeds shared or cumulative headroom")
                pins=make_codec(v2,stage["limits"],apply)
                binding=fingerprint([QA,stage,pins,st["cpu_identity"],st["cpu_actual"]["proof_sha256"],st["v1_billing_sha256"]])
                view={"experiment_id":roll.EXPERIMENT,"cap_usd":float(roll.CUMULATIVE),"completed_runs":[],"cap_approvals":[],
                      "storage_gib":0.0,"spent_usd":0.0,"reservations":{roll.V2:copy.deepcopy(data["reservations"][roll.V2])},
                      "view_only":True,"parent_claim_sha256":binding,"view_reserved_usd":str(GPU_CAP)}
                view_hash=hashlib.sha256((json.dumps(view,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()).hexdigest()
                handoff={"run_id":roll.V2,"record_namespace":roll.V2_ROOT,"volume_name":VOLUME,"source_commit":FIX,
                         "reserved_usd":str(GPU_CAP),"scope":"fixed 200; one failed v1 call, up to three new calls, two concurrent",
                         "ten_worker_authorized":False,"initial_view_sha256":view_hash,"issued_utc":stamp,"queues":roll.FROZEN,
                         "code_sha256":stage["code_sha256"],"limits_sha256":fingerprint(stage["limits"]),"review_sha256":stage["review_sha256"],
                         "operator_budget_sha256":VOTE,"replacement_scope_sha256":QA,"cpu_mount_sha256":st["cpu_actual"]["proof_sha256"],
                         "cpu_billing_sha256":digest(receipt),"v1_billing_sha256":st["v1_billing_sha256"],"v1_export_sha256":digest(provider_path),
                         "old_hold_usd":str(exp["unposted_hold"]),"cpu_total_allowance_usd":str(CPU_CAP),"cpu_posted_usd":actual["posted_usd"],
                         "parent_claim_sha256":binding,"independent_bound_usd":stage["bound_usd"],"codec_sha256":fingerprint(pins),
                         "funding_limits":totals(data,exp,history_extra,st)}
                st["funded"]={"run_id":roll.V2,"qa_sha256":QA,"stage":stage,"codec":pins,"binding":binding,"initial_view":view,
                              "handoff":handoff,"cpu_proof_sha256":st["cpu_actual"]["proof_sha256"]}
            else:
                require(stage==st["funded"]["stage"] and not (v2/"control").exists() and not (v2/"pilot-authorization.json").exists(),
                        "cannot re-fund after issuance or replay an already claimed v2")
        if mode=="reconcile":
            require("funded" in st,"no funded v2")
            verify_live_scope(v2,v2/"accounting/codec")
            view=read(v2/"accounting/view.json")
            child=read(v2/"pilot-billing-latest.json")
            identity=read(v2/"control/volume.json")
            require(child["source"]=="modal-billing-report" and child["run_id"]==roll.V2
                    and (child["volume_id"],child["capture_id"])==(identity["id"],identity["capture_id"])
                    and view["parent_claim_sha256"]==st["funded"]["binding"]
                    and (not child["settled"] or (not child["pending"] and child==read(v2/"pilot-billing-settled.json")))
                    and fingerprint(child)==view["fixed_200_accounting"]["statement_sha256"]
                    and read(v2/"billing-observations"/(fingerprint(child)+".json"))==child
                    and child["authorization_sha256"]==digest(v2/"pilot-authorization.json")
                    and child["volume_readback_sha256"]==digest(v2/"volume-readback.json")
                    and utc(child["as_of_utc"])<=utc(stamp),"incomplete or foreign v2 financial settlement")
            target_ids={*child["app_ids"],child["volume_id"]}
            require(roll.cumulative_rows(child["provider_rows"])==roll.cumulative_rows(
                    [x for x in exp_data["billing_rows"] if x["object_id"] in target_ids]),
                    "refresh child settlement to include newly posted rows")
            previous={r["run_id"]:r for r in data["completed_runs"]}
            bookings=view["completed_runs"]
            require([r["run_id"] for r in bookings]==child["bookings"] and set(st.get("v2_bookings",[]))<=set(child["bookings"])
                    and all(r["run_id"]==roll.V2 or r["run_id"].startswith(roll.V2+"-posted-") for r in bookings)
                    and all(sum((decimal(r[k+"_usd"]) for r in bookings),D(0))==decimal(child["published_by_category_usd"][k]) for k in roll.CATEGORIES),
                    "invalid child booking set")
            for r in bookings:
                if r["run_id"] in previous:
                    require(previous[r["run_id"]]==r,"v2 charge changed after import")
                else:
                    data["completed_runs"].append(copy.deepcopy(r))
                    data["spent_usd"]=float(decimal(data["spent_usd"])+sum((decimal(r[k+"_usd"]) for k in roll.CATEGORIES),D(0)))
                    data["storage_gib"]=float(decimal(data["storage_gib"])+decimal(r["storage_gib"]))
            require(set(view["reservations"])<={roll.NEW_HOLD} and decimal(view["reservations"].get(roll.NEW_HOLD,{}).get("estimated_usd",0))==
                    decimal(child["unposted_allowance_usd"]),"child reserve mismatch")
            data["reservations"].pop(roll.V2,None)
            hold(data,roll.NEW_HOLD,decimal(child["unposted_allowance_usd"]),stamp,"v2 unposted cost only")
            st["v2_bookings"]=child["bookings"]
            st["v2_statement_sha256"]=fingerprint(child)
        result=totals(data,exp,history_extra,st)
        # No new funding or post-crash materialization while either cap is exceeded.
        if mode in {"reserve-cpu","fund-v2"}:
            require(result["within_caps"],"shared or cumulative liabilities exceed the approval")
        result.update(mode=mode,run_id=roll.V2,opened_new_paid_calls=0,qa_sha256=QA,
                      v1_posted_usd=str(exp["posted"]),v1_unposted_usd=str(exp["unposted_hold"]),
                      cpu_posted_usd=st.get("cpu_actual",{}).get("posted_usd","0"),cpu_hold_usd=str(sum(
                        (decimal(data["reservations"].get(n,{}).get("estimated_usd",0)) for n in (CPU,CPU_HOLD)),D(0))),
                      prior_experiment_provision_usd=str(history_extra),provider_as_of_utc=stamp,provider_export_sha256=digest(provider_path),
                      v2_funded="funded" in st,ten_worker_authorized=False)
        if mode=="reconcile":
            cpu_compute=sum((decimal(r["cost"]) for r in st["cpu_rows"] if r["resource"] in ("CPU","Memory")),D(0))
            cpu_total=decimal(st["cpu_actual"]["posted_usd"])
            funds={"v1_capture_id":roll.OLD_CAPTURE,"v1_volume_id":roll.OLD_VOLUME,"v1_credit":0,
                   "v1_provider_as_of_utc":stamp,"v1_posted_usd":str(exp["posted"]),
                   "v1_compute_usd":str(exp["posted_compute"]),"cpu_check_posted_usd":str(cpu_total),
                   "cpu_check_compute_usd":str(cpu_compute),"precursor_cost_usd":str(exp["posted"]+cpu_total),
                   "precursor_compute_usd":str(exp["posted_compute"]+cpu_compute),
                   "v2_capture_id":child["capture_id"],"v2_as_of_statement_sha256":fingerprint(child),
                   "v2_posted_usd":child["published_total_usd"],
                   "combined_posted_usd":str(exp["posted"]+cpu_total+decimal(child["published_total_usd"])),**result}
            st["combined_finance"]=funds
            st["combined_quote"]=None
            if child["settled"] and not child["pending"] and result["within_caps"] and (v2/"verified-observations.json").exists() and (v2/"step-5-projection.json").exists():
                st["combined_quote"]=roll.combined_forecast(v2,child,funds)
        st["last_result"]=result
        st["owned_hold_snapshot"]={k:copy.deepcopy(v) for k,v in data["reservations"].items() if k in ACTIVE}
        if apply:
            require(all(p.is_file() and digest(p)==h for p,h in hashes.items()),"input evidence changed during locked transaction")
            if mode=="fund-v2":
                require(stage_inputs(v2,host)==stage,"staged source changed during funding")
            publish(ledger,data)
            materialize(v2,st)
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("reserve-cpu","settle-cpu","fund-v2","reconcile"))
    for n in ("v2-record","ledger","host","provider"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--apply",action="store_true")
    a=p.parse_args()
    result=transaction(a.mode,a.v2_record,a.ledger,a.host,a.provider,apply=a.apply)
    print(json.dumps(result,sort_keys=True,indent=2))
    return 0 if result["within_caps"] else 2


if __name__=="__main__":
    raise SystemExit(main())
