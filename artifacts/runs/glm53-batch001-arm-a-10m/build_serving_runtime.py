"""Keep matched serving engines on the known vLLM stack, with the repaired build dependency."""

import fcntl
import json
import tomllib

import modal
import serve_runtime_patch as patch
from build_runtime import CONTROL, record_cpu_intent
from prepare_input import RUN, digest, load, publish, verify
from resume_approved import LOCK_SHA,check_active_funding

BASE="im-fCBjQGbNaxANP6uXkwNCfE"


def main():
    check_active_funding()
    finish=RUN/"serving-environment.json"
    if finish.exists():return load(finish)
    pkgs=load(RUN/"runtime-inventory.json")["distributions"]; evidence=load(RUN/"gpu-environment/evidence.json")
    lock=tomllib.loads((RUN/"gpu-environment/pylock.toml").read_text());sp,=[p for p in lock["packages"] if p["name"]=="setuptools"]
    verify(evidence["lock_sha256"]==LOCK_SHA and sp["version"]=="84.1.0" and pkgs["setuptools"]["version"]=="80.10.2","Different serving patch")
    wheel,=sp["wheels"];expected=evidence["packages"]["setuptools"]["metadata_sha256"]
    built=CONTROL/"built-serving-image.json"
    if not built.exists():
        base=modal.Image.from_id(BASE).add_local_file(RUN/"serve_runtime_patch.py","/root/serve_runtime_patch.py",copy=True)
        image=base.run_function(patch.patch_setuptools,args=(wheel["url"],wheel["hashes"]["sha256"],expected),
                                cpu=(2,2),memory=(8192,8192),timeout=480,include_source=False)
        app=modal.App("glm53-arm-a-10m-serving-image-build",include_source=False)
        with app.run(environment_name="main"):
            a=record_cpu_intent("serving-build",app.app_id,2,8,480)
            image.build(app)
            publish(built,{"image_id":image.object_id,"base_image_id":BASE,"app_id":app.app_id,"lock_sha256":LOCK_SHA})
            publish(a/"returned.json",load(built))
    b=load(built); app=modal.App("glm53-arm-a-10m-serving-image-check",include_source=False)
    fn=app.function(name="check_serving_image",image=modal.Image.from_id(b["image_id"]),cpu=(2,2),memory=(12288,12288),
         timeout=420,startup_timeout=180,retries=0,max_containers=1,min_containers=0,single_use_containers=True,
         scaledown_window=2,serialized=True,include_source=False)(patch.read_serving_runtime)
    with app.run(environment_name="main",detach=True):
        a=record_cpu_intent("serving-check",app.app_id,2,12,420)
        call=fn.spawn();publish(a/"call.json",{"call_id":call.object_id,"app_id":app.app_id})
    actual=call.get(timeout=600)
    refs={k:[p["version"],p["metadata_sha256"]] for k,p in pkgs.items()};refs["setuptools"]=["84.1.0",expected]
    verify(actual["call_id"]==call.object_id and actual["vllm"]=="0.34.0" and actual["torch"]=="2.14.0+cu130","Serving engine version drift")
    verify(actual["packages"]==refs,"A second serving package changed")
    publish(a/"returned.json",actual)
    out={**b,"verified_call_id":call.object_id,"wheel_sha256":wheel["hashes"]["sha256"],"metadata_sha256":expected,
         "vllm":actual["vllm"],"torch":actual["torch"],"unchanged_distribution_metadata":len(refs)-1,
         "setuptools":"84.1.0","original_inventory_sha256":digest(RUN/"runtime-inventory.json"),"passed":True}
    publish(finish,out);return out


if __name__=="__main__":
    with (CONTROL/".serving-image.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with modal.enable_output():print(json.dumps(main(),sort_keys=True),flush=True)
