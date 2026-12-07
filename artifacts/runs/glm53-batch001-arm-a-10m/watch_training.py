"""Wait for an optimizer log event, then independently read the bound Volume receipt."""

import json
import subprocess
import sys
from pathlib import Path
import modal
from prepare_input import RUN, load, publish, verify


def watch(minimum):
    local=RUN/"control/train-01"; c=load(local/"call.json"); ticket=load(local/"intent.json")
    out=modal.Volume.from_name(ticket["out_name"],environment_name="main",version=2,create_if_missing=False)
    out.hydrate();verify(out.object_id==ticket["out_id"],"Other checkpoint volume")
    def observed():
        try: p=json.loads(b"".join(out.read_file("control/training-progress.json")))
        except (FileNotFoundError,modal.exception.NotFoundError):return False
        verify(p["call_id"]==c["call_id"] and p["manifest_sha256"]==ticket["manifest_sha256"],"Foreign progress")
        if p["step"]<minimum:return False
        if minimum>=500:
            meta=json.loads(b"".join(out.read_file("checkpoints/A/resume_metadata.json")))
            if meta["step"]<minimum:return False
            p={**p,"independently_read_rolling_step":meta["step"],"independently_read_rolling_exposures":meta["tokens_seen"],
               "rolling_data_cursor_hash":meta["data_cursor_hash"],"sealed_10m":False}
        publish(local/f"observed-at-least-{minimum}.json",p)
        print(json.dumps(p,sort_keys=True),flush=True)
        return True
    if observed():return
    args=["modal","app","logs",c["app_id"],"--env","main","--function-call",c["call_id"],"--source","stdout","--follow"]
    proc=subprocess.Popen(args,stdout=subprocess.PIPE,text=True,bufsize=1)
    try:
        for line in proc.stdout:
            i=line.find("{")
            if i<0:continue
            try:p,_=json.JSONDecoder().raw_decode(line[i:])
            except (TypeError,ValueError):continue
            if p.get("call_id")==c["call_id"] and p.get("step",0)>=minimum and observed():return
        if not observed():raise RuntimeError("Provider log stream ended without a verified optimizer event")
    finally:
        proc.terminate()
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()


if __name__=="__main__":
    watch(int(sys.argv[1]))
