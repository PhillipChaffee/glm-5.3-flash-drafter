"""Build once on CPU and reopen the resulting immutable image before H200 dispatch."""

import fcntl
import hashlib
import json
import subprocess
import time
from decimal import Decimal as D
import modal
import runtime_builder
from prepare_input import RUN, digest, load, publish, verify
from resume_approved import LOCK_COMMIT, LOCK_PATH, LOCK_SHA, REPO, check_active_funding

BASE="docker.io/library/python@sha256:edae18c4b26f1280db85083882a31a55abaa577c12a3b2f15bfd72b9b88c2476"
CPU_RATE=D(".0000131"); MEM_RATE=D(".00000222")
CONTROL=RUN/"control"


def record_cpu_intent(stage,app_id,cores,ram,seconds):
    rows=[load(p) for p in CONTROL.glob("*/intent.json") if load(p).get("stage") in ("preflight","locked-input","runtime-build","runtime-check","serving-build","serving-check")]
    bound=(cores*CPU_RATE+ram*MEM_RATE)*(seconds+225)
    verify(sum(D(x["maximum_compute_usd"]) for x in rows)+bound<=1, "CPU preparation allowance would be exceeded")
    attempts=[r for r in rows if r["stage"]==stage]
    for old in attempts:
        verify((CONTROL/old["attempt"]/"failed.json").is_file(), "Earlier CPU attempt still owns its slot")
    name=f"{stage}-{len(attempts)+1:02d}";out=CONTROL/name;out.mkdir(exist_ok=False)
    publish(out/"intent.json",{"stage":stage,"attempt":name,"app_id":app_id,"gpu":None,"cpu":cores,"ram_gib":ram,
            "timeout":seconds,"startup":180,"issued":time.time(),"maximum_compute_usd":str(bound),"lock_sha256":LOCK_SHA})
    return out


def run():
    check_active_funding()
    if (RUN/"environment-lock-receipt.json").exists():
        return load(RUN/"environment-lock-receipt.json")
    source=RUN/"image-build-input"
    for name in ("gpu/check_trainer_lock.py","gpu/arm-a-trainer/evidence.json",LOCK_PATH):
        data=subprocess.check_output(["git","-C",str(REPO),"show",LOCK_COMMIT+":"+name]); p=source/name.removeprefix("gpu/")
        p.parent.mkdir(exist_ok=True,parents=True)
        if p.exists():verify(p.read_bytes()==data,"Changed committed build input")
        else:p.write_bytes(data)
    site=load(source/"arm-a-trainer/evidence.json")["site_packages_sha256"]
    built=RUN/"control/built-training-image.json"
    if not built.exists():
        base=modal.Image.from_registry(BASE).add_local_dir(source,"/opt/glm-lock",copy=True)
        base=base.add_local_file(RUN/"runtime_builder.py","/root/runtime_builder.py",copy=True)
        image=base.run_function(runtime_builder.build_locked_runtime,args=(LOCK_SHA,site),
             cpu=(4,4),memory=(16*1024,16*1024),timeout=1500,include_source=False)
        app=modal.App("glm53-arm-a-10m-locked-image-build",include_source=False)
        with app.run(environment_name="main"):
            attempt=record_cpu_intent("runtime-build",app.app_id,4,16,1500)
            print("Building locked image on CPU, App "+app.app_id,flush=True)
            try: image.build(app)
            except Exception as ex:
                publish(attempt/"build-error.json",{"type":type(ex).__name__,"message":str(ex)[:2200]});raise
            verify(isinstance(image.object_id,str) and image.object_id.startswith("im-"), "No provider image ID")
            publish(built,{"image_id":image.object_id,"base":BASE,"lock_sha256":LOCK_SHA,"app_id":app.app_id,"builder_sha256":digest(RUN/"runtime_builder.py")})
            publish(attempt/"returned.json",load(built))
    image_id=load(built)["image_id"]
    image=modal.Image.from_id(image_id)
    app=modal.App("glm53-arm-a-10m-locked-image-check",include_source=False)
    fn=app.function(name="verify_locked_image",image=image,cpu=(2,2),memory=(12288,12288),timeout=600,startup_timeout=180,
         retries=0,min_containers=0,max_containers=1,single_use_containers=True,scaledown_window=2,serialized=True,include_source=False)(runtime_builder.inspect_built_runtime)
    with app.run(detach=True,environment_name="main"):
        attempt=record_cpu_intent("runtime-check",app.app_id,2,12,600)
        call=fn.spawn();publish(attempt/"call.json",{"call_id":call.object_id,"app_id":app.app_id})
    result=call.get(timeout=780)
    verify(result["call_id"]==call.object_id and result["attestation"]["lock_sha256"]==LOCK_SHA
           and result["attestation"]["site_packages_sha256"]==site and result["attestation"]["torch"]=="2.14.0+cu130","Linux CPU runtime attestation failed")
    publish(attempt/"returned.json",result)
    receipt={"passed":True,"image_id":image_id,"base":BASE,"commit":LOCK_COMMIT,"lock_path":LOCK_PATH,"lockfile_sha256":LOCK_SHA,
             "license_authorization_sha256":digest(RUN/"license-authorization.json"),"accepted_license_findings":20,
             "reported_advisories":0,"cpu_call_id":call.object_id,**result["attestation"]}
    publish(RUN/"environment-lock-receipt.json",receipt)
    return receipt


if __name__=="__main__":
    with (CONTROL/".runtime-build.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with modal.enable_output(): print(json.dumps(run(),sort_keys=True),flush=True)
