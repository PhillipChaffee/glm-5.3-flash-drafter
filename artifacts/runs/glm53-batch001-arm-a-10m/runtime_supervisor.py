"""Run the attested model interpreter. The provider SDK remains outside its Python path."""

import io
import json
import os
import subprocess

import training_operation as op


def execute_locked_stage(ticket):
    import modal
    volume, _=op.open_run(ticket);call=modal.current_function_call_id()
    op.check(op.sha(op.META/"license-authorization.json")==ticket["license_authorization_sha256"] and
             op.sha(op.META/"environment-lock-receipt.json")==ticket["environment_lock_receipt_sha256"],"Changed runtime authorization")
    for filename,h in ticket["locked_source_files"].items():
        op.check(op.sha(op.Path("/root")/filename)==h,"Changed staged worker source: "+filename)
    owner={"call_id":call,"app_id":ticket["app_id"],"manifest_sha256":op.MANIFEST,"expires":ticket["expires"]}
    claim="control/"+("trainer-owner.json" if ticket["stage"]=="train" else ticket["stage"]+"-owner.json")
    file=op.OUTPUT/claim
    if not file.exists():
        with volume.batch_upload(force=False) as up:
            up.put_file(io.BytesIO((json.dumps(owner,sort_keys=True)+"\n").encode()),claim)
        volume.reload()
    op.check(op.read(file)==owner,"Another provider call owns this stage")
    env={k:os.environ[k] for k in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES","NVIDIA_DRIVER_CAPABILITIES","NVIDIA_REQUIRE_CUDA") if k in os.environ}
    driver_paths=[p for p in os.environ.get("LD_LIBRARY_PATH","").split(":") if p and p.startswith(("/usr/local/nvidia/","/usr/lib/","/lib/","/usr/local/cuda/compat")) and "site-packages" not in p]
    if driver_paths:env["LD_LIBRARY_PATH"]=":".join(driver_paths)
    env.update(PATH="/opt/arm-a-trainer/bin:/usr/local/bin:/usr/bin:/bin",HOME="/tmp",OMP_NUM_THREADS=str(ticket["cpu"]),MKL_NUM_THREADS=str(ticket["cpu"]),
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    result=None
    with subprocess.Popen(["/opt/arm-a-trainer/bin/python","-I","-B","/root/isolated_step.py"],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True,bufsize=1,env=env) as child:
        child.stdin.write(json.dumps({"ticket":ticket,"call_id":call})+"\n");child.stdin.flush()
        try:
            for line in child.stdout:
                try: event=json.loads(line)
                except ValueError:event={}
                kind=event.get("locked_trainer_event") if isinstance(event,dict) else None
                if kind=="commit":
                    volume.commit();child.stdin.write("committed\n");child.stdin.flush()
                elif kind=="result":
                    op.check(result is None,"Repeated result");result=event["result"]
                else:print(line,end="",flush=True)
        except BaseException:
            child.kill();raise
        if child.wait()!=0:raise RuntimeError(f"Locked {ticket['stage']} interpreter exited with {child.returncode}")
    op.check(result and result["call_id"]==call,"No result bound to the funded call")
    return result
