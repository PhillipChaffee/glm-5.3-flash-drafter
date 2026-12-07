"""Join paid input intents, function IDs, on-volume lease receipts, and independently downloaded bytes."""
import json
import hashlib
from pathlib import Path

BINDING=("slot","run_id","volume_id","capture_id","queue_sha256","code_sha256","lease_id","app_id")
PHASES={"interrupt":{"shard0-prove-recovery"},"collect":{"shard0-resume","shard1-collect"}}

def read(path): return json.loads(path.read_bytes())
def check(ok,why):
    if not ok: raise ValueError(why)

def join_leases(control,download,download_receipt):
    identity=read(control/"volume.json");terminal=read(control/"terminal-decision.json")
    check(download_receipt["volume_id"]==identity["id"] and download_receipt["capture_id"]==identity["capture_id"] and
          download_receipt["bytes"]==sum(e["bytes"] for e in download_receipt["objects"].values()),"unbound transfer totals/identity")
    partial=terminal["kind"]=="deliberately_stopped_partial"
    results={};calls=set()
    for phase,allowed in PHASES.items():
        folder=control/phase
        if partial and not folder.exists(): continue
        intent=read(folder/"phase.intent.json");app=read(folder/"app.json")["app"]
        check(set(intent["slots"])==allowed and intent["volume_id"]==identity["id"],"phase intent differs")
        expected={s for s in allowed if (folder/(s+".intent.json")).is_file()}
        check(partial or expected==allowed,"missing slot intent")
        for slot in expected:
            ticket=read(folder/(slot+".intent.json"))
            call_path=folder/(slot+".call.json")
            check(call_path.is_file(),"unresolved submit intent; reconcile the recorded app before settling")
            call=read(call_path);check(call["app"]==ticket["app_id"]==app and all(call[k]==ticket[k] for k in BINDING),"submitted ticket differs")
            check(call["call"] not in calls,"duplicate function call identity");calls.add(call["call"])
            check(call["volume_id"]==identity["id"] and call["capture_id"]==identity["capture_id"],"wrong lease root")
            started_file=f"leases/{slot}/started.json";returned_file=f"leases/{slot}/returned.json"
            def load_object(rel):
                entry=download_receipt["objects"].get(rel)
                if entry is None:return None
                data=(download/rel).read_bytes()
                check(len(data)==entry["bytes"] and hashlib.sha256(data).hexdigest()==entry["sha256"],"worker receipt differs from transfer")
                u=json.loads(data);check(all(u.get(k)==ticket[k] for k in BINDING) and u["call_id"]==call["call"] and bool(u["input_id"]),"foreign worker receipt")
                return u
            started=load_object(started_file);ret=load_object(returned_file)
            if not partial:check(started is not None and ret is not None,"worker return missing; incomplete charge remains reserved")
            if ret is not None:
                check(started is not None and ret["input_id"]==started["input_id"] and ret["started"]==started["utc_unix"] and ret["finished"]>=ret["started"],"invalid worker clock/identity")
                local_path=folder/(slot+".result.json")
                if local_path.exists():check(read(local_path)==ret,"downloaded and returned worker receipts differ")
                elif not partial:raise ValueError("missing host result for complete pilot")
            results[slot]={"app":app,"call":call["call"],"ticket":ticket,"returned":ret,"started":started}
    check(bool(results) and (partial or set(results)==set.union(*PHASES.values())),"incomplete pilot claims")
    return results
