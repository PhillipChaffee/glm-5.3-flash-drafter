"""Read only this run's provider charges and settle the parent hold after dispatch has ended."""

import asyncio
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D

from modal._utils.async_utils import synchronize_api
from modal.client import _Client
from modal_proto import api_pb2 as pb

from authorize import KEY, LEDGER
from prepare_input import RUN, digest, load, publish, verify


@synchronize_api
async def get_states(apps):
    client=await _Client.from_env()
    async def one(aid):
        a,t=await asyncio.gather(client.stub.AppGetLifecycle(pb.AppGetLifecycleRequest(app_id=aid)),
            client.stub.TaskList(pb.TaskListRequest(environment_name="main",app_id=aid)))
        return {"app_id":aid,"provider_state":pb.AppState.Name(a.lifecycle.app_state),"active_tasks":len(t.tasks),"stopped":a.lifecycle.stopped_at}
    return await asyncio.wait_for(asyncio.gather(*(one(i) for i in apps)),25)


def snapshot():
    intents=[load(p) for p in sorted((RUN/"control").glob("*-*/intent.json"))]
    apps={x["app_id"] for x in intents};vol=load(RUN/"control/output-volume.json")["id"]
    ids=apps|{vol};now=datetime.now(UTC)
    for image in ("built-training-image.json","built-serving-image.json"):
        if (RUN/"control"/image).is_file():
            ids.add(load(RUN/"control"/image)["image_id"])
    all_rows=json.loads(subprocess.check_output(["modal","billing","report","--start","2026-12-05","--end",(now+timedelta(days=1)).date().isoformat(),
        "-r","h","--show-resources","--json"],timeout=30))
    rows=[x for x in all_rows if x["object_id"] in ids]
    keys=[(x["object_id"],x["interval_start"],x["resource"]) for x in rows]
    verify(len(set(keys))==len(keys) and all(D(str(x["cost"]))>=0 for x in rows),"Unexpected provider billing row")
    paid=sum(D(str(x["cost"])) for x in rows); states=get_states(sorted(apps))
    upper=sum(D(x["maximum_compute_usd"]) for x in intents)
    result={"as_of_utc":now.isoformat(),"object_ids":sorted(ids),"apps":states,"billing_rows":rows,"posted_usd":str(paid),
            "submitted_compute_ceiling_usd":str(upper),"active_gpu_task_reported":any(r["active_tasks"] and any(x["app_id"]==r["app_id"] and x["gpu"] for x in intents) for r in states)}
    path=RUN/"provider"/("usage-"+now.strftime("%Y%m%dT%H%M%S%fZ")+".json")
    publish(path,result)
    return path,result


def settle(path,result):
    verify(all(r["provider_state"]=="APP_STATE_STOPPED" and not r["active_tasks"] for r in result["apps"]), "An owned app is not stopped")
    verify((RUN/"benchmark-summary.json").is_file() or ((RUN/"dispatch-blocked.json").is_file() and not (RUN/"license-authorization.json").is_file()) or
           (RUN/"current-budget-stop.json").is_file(),"Run is still executable")
    with (LEDGER.parent/".qualification-budget.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ledger=load(LEDGER); key=KEY+"-accounting"; hold=KEY+"-unposted"
        previous=ledger.setdefault(key,{"paid_resource_intervals":{}})["paid_resource_intervals"]
        delta={"gpu":D(0),"cpu_ram":D(0),"egress":D(0),"storage":D(0),"other":D(0)};seen=set()
        for row in result["billing_rows"]:
            k="/".join((row["object_id"],row["interval_start"],row["resource"]));seen.add(k);cost=D(str(row["cost"]))
            prev=D(previous.get(k,"0"));verify(cost>=prev,"Provider restated a previous charge downwards; reconcile before booking")
            s=row["resource"].lower()
            category="gpu" if any(x in s for x in ("gpu","h200")) else "cpu_ram" if any(x in s for x in ("cpu","memory")) else "egress" if "egress" in s else "storage" if "storage" in s or "volume" in s else "other"
            delta[category]+=cost-prev;previous[k]=str(cost)
        verify(set(previous)<=seen,"Provider snapshot is incomplete")
        booked=sum(delta.values())
        if booked:
            ledger["spent_usd"]=float(D(str(ledger["spent_usd"]))+booked)
            ledger["completed_runs"].append({"run_id":KEY+"-posted-"+digest(path),"recorded_at":result["as_of_utc"],"elapsed_seconds":0,
                "storage_gib":0,**{k+"_usd":str(v) for k,v in delta.items()},"basis":"provider_resource_interval_deltas"})
        paid=D(result["posted_usd"]);upper=D(result["submitted_compute_ceiling_usd"])
        # A gated run kept metadata only. A completed run provision covers 32 GiB plus delayed deletion and small receipts.
        retained=D("9") if (RUN/"benchmark-summary.json").exists() else D("0.01")
        retained=max(retained,D("9") if any(p.parent.name.startswith("train-") for p in (RUN/"control").glob("*/intent.json")) else D(0))
        provision=max(D(0),upper+retained-paid)
        verify(paid+provision<=200 and (KEY in ledger["reservations"] or hold in ledger["reservations"]), "Incremental budget mismatch")
        ledger["reservations"].pop(KEY,None)
        ledger["reservations"][hold]={"estimated_usd":str(provision),"purpose":"Stopped tasks, possible unposted charges only","timeout_seconds":0}
        with tempfile.NamedTemporaryFile("w",dir=LEDGER.parent,delete=False) as out:
            json.dump(ledger,out,sort_keys=True,indent=2);out.write("\n");out.flush();os.fsync(out.fileno())
        os.replace(out.name,LEDGER)
        stamp={"provider_snapshot":str(path.relative_to(RUN)),"provider_snapshot_sha256":digest(path),"posted_usd":str(paid),"remaining_unposted_provision_usd":str(provision),
               "executable_reservation":False,"within_200_usd":paid+provision<=200}
        publish(RUN/"provider"/("settlement-"+digest(path)+".json"),stamp)
        print(json.dumps(stamp))


if __name__=="__main__":
    path,result=snapshot()
    print(json.dumps({k:result[k] for k in ("as_of_utc","posted_usd","submitted_compute_ceiling_usd","apps")}))
    if len(sys.argv)>1 and sys.argv[1]=="close":settle(path,result)
