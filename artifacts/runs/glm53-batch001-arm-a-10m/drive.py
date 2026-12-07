"""Continue the first checkpoint and its benchmarks without re-submitting an existing input."""

import json
import time
from pathlib import Path

import modal
from launch import CONTROL, submit
from prepare_input import RUN, load, publish, verify
from score_benchmarks import summarize

REMOTE_RESULTS={"train":"training-result.json","export":"export-result.json","benchmark":"benchmark-result.json"}
FAILED={"FAILURE","INIT_FAILURE","TERMINATED","TIMEOUT"}


def recover(stage,attempt):
    ticket=load(attempt/"intent.json")
    verify((attempt/"call.json").is_file(), "Dispatch intent has no acknowledged call; reconcile before resubmission")
    cid=load(attempt/"call.json")["call_id"]
    call=modal.FunctionCall.from_id(cid)
    vol=modal.Volume.from_name(ticket["out_name"],version=2,environment_name="main",create_if_missing=False)
    vol.hydrate();verify(vol.object_id==ticket["out_id"],"Foreign checkpoint volume")
    while True:
        try:
            result=call.get(timeout=min(25,max(0,ticket["expires"]-time.time())))
        except (TimeoutError,modal.exception.TimeoutError):
            result=None
        except Exception as exc:
            graph=call.get_call_graph()
            exact=[r for r in graph if r.function_call_id==cid]
            if exact and any(r.status.name in FAILED for r in exact):
                publish(attempt/"failed.json",{"call_id":cid,"states":[r.status.name for r in exact],"message":str(exc)[:600]})
                raise RuntimeError("Provider reports terminal failure for "+cid) from exc
            if exact and all(r.status.name=="SUCCESS" for r in exact):
                result=json.loads(b"".join(vol.read_file("control/"+REMOTE_RESULTS[stage])))
            else:
                result=None
                time.sleep(min(5,max(0,ticket["expires"]-time.time())))
        if result is not None:
            verify(result["call_id"]==cid,"Result belongs to another input")
            publish(attempt/"returned.json",result)
            return result
        if time.time()>=ticket["expires"]:
            call.cancel(terminate_containers=True)
            publish(attempt/"expired.json",{"call_id":cid,"expires":ticket["expires"]})
            raise TimeoutError("Stopped the funded call at its wall-clock deadline: "+cid)


def run():
    for stage in REMOTE_RESULTS:
        attempt=CONTROL/(stage+"-01")
        if (attempt/"returned.json").is_file():
            continue
        if (attempt/"intent.json").is_file():
            recover(stage,attempt)
        else:
            try:
                submit(stage)
            except Exception:
                if not (attempt/"call.json").is_file():
                    raise
                recover(stage,attempt)
    return summarize()


if __name__=="__main__":
    print(json.dumps(run()["timing_groups"],indent=2))
