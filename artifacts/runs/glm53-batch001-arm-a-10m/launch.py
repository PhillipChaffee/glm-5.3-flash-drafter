"""Launch one bounded task and keep its Modal call ID before waiting for its result."""

import fcntl
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
from decimal import Decimal as D
from pathlib import Path

import modal
import training_operation as op
from authorize import APPROVAL, ENVELOPES, KEY, LEDGER
from prepare_input import RUN, VOLUMES, digest, load, publish, verify
from resume_approved import LOCK_SHA, check_active_funding

ROOT = RUN.parents[2]
IMAGE = "im-fCBjQGbNaxANP6uXkwNCfE"
COMMIT = "b44eeb46d3a0b8d286fcef53a01985ccfa9ee557"
OUT = "glm53-batch001-arm-a-native-10m-v1"
CONTROL = RUN / "control"
RESOURCES = {"preflight": (None,2,16,900,"cpu_preflight"), "train": ("H200:1",4,48,86400,"training_compute"),
             "locked-input": (None,2,16,480,"cpu_preflight"),
             "export": (None,4,48,900,"benchmark_compute"), "benchmark": ("H200:4",8,64,7600,"benchmark_compute")}
STARTUP = 180
CLOSE = 45


def staged_package():
    items = subprocess.check_output(["git","-C",str(ROOT),"archive",COMMIT,"gpu","glm_flash_drafter"])
    pkg = RUN / "package"
    with tarfile.open(fileobj=io.BytesIO(items)) as source:
        for item in source:
            if not item.isfile() or not item.name.endswith((".py","requirements-gpu.in")):
                continue
            dest = pkg / item.name
            raw = source.extractfile(item).read()
            dest.parent.mkdir(exist_ok=True, parents=True)
            if dest.exists():
                verify(dest.read_bytes() == raw, "Changed pinned package: "+item.name)
            else:
                with dest.open("xb") as file:
                    file.write(raw)
    return pkg


def open_output():
    if not (CONTROL / "output-volume.json").exists():
        modal.Volume.objects.create(OUT,environment_name="main",version=2,allow_existing=False)
        out = modal.Volume.from_name(OUT,environment_name="main",version=2,create_if_missing=False)
        out.hydrate()
        verify(not out.listdir("/"), "Expected a new empty checkpoint volume")
        publish(CONTROL/"output-volume.json",{"name":OUT,"id":out.object_id})
    out = modal.Volume.from_name(OUT,environment_name="main",version=2,create_if_missing=False)
    out.hydrate()
    verify(out.object_id == load(CONTROL/"output-volume.json")["id"], "Changed checkpoint volume")
    return out


def submit(stage,ack_only=False):
    gpu, cores, ram, secs, envelope = RESOURCES[stage]
    CONTROL.mkdir(exist_ok=True)
    with (CONTROL / ".submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_active_funding()
        locked=stage in ("locked-input","train","export")
        image_id=IMAGE
        if locked:
            proof = load(CONTROL/"preflight-passed.json")
            verify(proof["status"] == "trainer_input_verified" and proof["positions"] == 10004436
                   and proof["manifest_sha256"] == APPROVAL["manifest_sha256"] and len(proof["probes"]) == 13, "No verified preflight")
            env_receipt = load(RUN/"environment-lock-receipt.json")
            verify(env_receipt["passed"] is True and env_receipt["image_id"]!=IMAGE and env_receipt["lockfile_sha256"]==LOCK_SHA
                   and env_receipt["license_authorization_sha256"]==digest(RUN/"license-authorization.json") and env_receipt["reported_advisories"]==0
                   and env_receipt["site_packages_sha256"]==load(RUN/"gpu-environment/evidence.json")["site_packages_sha256"], "Unverified training runtime")
            image_id=env_receipt["image_id"]
            archived = subprocess.check_output(["git","-C",str(ROOT),"show",env_receipt["commit"]+":"+env_receipt["lock_path"]])
            verify(hashlib.sha256(archived).hexdigest() == env_receipt["lockfile_sha256"], "Training lock is not committed at the audited revision")
            verify(load(RUN/"funding-reconciliation.json")["within_cumulative_cap"], "Cumulative funding not reconciled")
        if stage=="train":
            checked=load(CONTROL/"locked-input-passed.json")
            verify(checked["image_id"]==image_id and checked["status"]=="isolated_input_verified" and
                   checked["manifest_sha256"]==APPROVAL["manifest_sha256"] and checked["site_packages_sha256"]==env_receipt["site_packages_sha256"],"No native input proof on this image")
        if stage in ("export","benchmark"):
            tr = load(CONTROL/"train-01/returned.json")
            verify(tr["status"]=="stopped_at_ceiling" and tr["tokens_seen"]==10000000 and tr["manifest_sha256"]==APPROVAL["manifest_sha256"]
                   and tr["resume_verified"],"No completed production milestone")
            target_provenance=RUN.parent/"glm53-arm-a-native-trainer-qualification/evidence/target-weight-metadata.json"
            verify(digest(target_provenance)=="6974f46d7d3640dcf29ea755986e15e6b67cf3abd47fc6ec7a71c7bbc9fbbc17" and
                   load(target_provenance)["model_pin"]=="46a050bec13002ad29ee795c16e61cf4fa3c4a9c", "Different serving target provenance")
        if stage=="benchmark":
            exp=load(CONTROL/"export-01/returned.json")
            verify(exp["status"]=="verified_export" and exp["milestone"]==10000000 and exp["verified_tensors"]==62, "No verified serving export")
            serve=load(RUN/"serving-environment.json")
            verify(serve["passed"] and serve["base_image_id"]==IMAGE and serve["vllm"]=="0.34.0" and serve["lock_sha256"]==LOCK_SHA,
                   "No verified serving image")
            image_id=serve["image_id"]
        rate = (int(gpu.split(":")[1]) * D("0.001386") if gpu else D(0)) + cores*D("0.0000131") +ram*D("0.00000222")
        bound = (secs + STARTUP + CLOSE)*rate
        prior = sorted(CONTROL.glob(f"{stage}-*/intent.json"))
        if stage != "preflight":
            verify(not prior, f"A {stage} call has already been claimed")
        for p in prior:
            verify(p.with_name("failed.json").exists(), "An earlier attempt is not conclusively unsuccessful")
        scope={k for k,rs in RESOURCES.items() if rs[-1]==envelope}
        if envelope=="cpu_preflight":scope.update(("runtime-build","runtime-check","serving-build","serving-check"))
        all_stage=[p for p in CONTROL.glob("*/intent.json") if load(p).get("stage") in scope]
        verify(sum(D(load(p)["maximum_compute_usd"]) for p in all_stage) + bound <= D(ENVELOPES[envelope]), "Stage cap exceeded")
        pkg = staged_package()
        out = open_output()
        mounts = {"/output": out}
        for alias, (name, expected) in VOLUMES.items():
            v = modal.Volume.from_name(name,environment_name="main",version=2,create_if_missing=False)
            v.hydrate(); verify(v.object_id == expected, f"Different capture volume for {alias}")
            mounts["/corpus/"+alias] = v.read_only()
        weights = modal.Volume.from_name("glm-serve-weights",environment_name="main",create_if_missing=False)
        weights.hydrate(); verify(weights.object_id == "vo-Ui9FEDKtK5wwSZi6rhqj5V","Wrong weights")
        mounts["/weights"] = weights.read_only()
        if stage=="export":
            ref=modal.Volume.from_name("glm53-layer-stream-exp1-cache",environment_name="main",version=2,create_if_missing=False)
            ref.hydrate();verify(ref.object_id=="vo-WxYeFuXvpcqghWhxfmZw6O","Different reference export schema volume")
            mounts["/prior"]=ref.read_only()
        image = modal.Image.from_id(image_id)
        for name in ("gpu","glm_flash_drafter"):
            image = image.add_local_dir(pkg/name, "/root/"+name, ignore=["**/__pycache__/**","**/*.pyc"])
        app = modal.App(f"{OUT}-{stage}",include_source=False)
        image = image.add_local_file(RUN/"training_operation.py", "/root/training_operation.py")
        if locked:
            from runtime_supervisor import execute_locked_stage
            entry=execute_locked_stage
            worker_files=["runtime_supervisor.py","isolated_step.py"]
            if stage=="train":worker_files+=["train_arm.py"]
            if stage=="export":worker_files+=["benchmark_arm.py"]
            for n in worker_files:image=image.add_local_file(RUN/n,"/root/"+n)
            image=image.add_local_file(RUN/"environment-lock-receipt.json","/root/first-10m/environment-lock-receipt.json")
            image=image.add_local_file(RUN/"license-authorization.json","/root/first-10m/license-authorization.json")
        elif stage=="benchmark":
            import benchmark_arm
            entry=getattr(benchmark_arm,stage)
            image=image.add_local_file(RUN/"benchmark_arm.py","/root/benchmark_arm.py")
            if stage=="benchmark":
                image=image.add_local_dir(RUN/"bench-inputs","/root/bench-inputs")
        else:
            entry=op.preflight
        if stage in ("export","benchmark"):
            image=image.add_local_file(target_provenance,"/root/first-10m/target-weight-metadata.json")
        image = image.add_local_file(RUN/"inputs/native-capture.json", "/corpus/native-capture.json")
        for name, path in {"handoff.json":RUN/"inputs/handoff.json","operator-approval.json":RUN/"operator-approval.json"}.items():
            image = image.add_local_file(path,"/root/first-10m/"+name)
        fn = app.function(name=stage, image=image,gpu=gpu,cpu=(cores,cores),memory=(ram*1024,ram*1024),
                          timeout=secs,startup_timeout=STARTUP,volumes=mounts,max_containers=1,min_containers=0,
                          buffer_containers=0,single_use_containers=True,scaledown_window=2,retries=0,include_source=False,serialized=True,
                          env={"PYTHONPATH":"/root", "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1", "HF_HUB_DISABLE_TELEMETRY":"1",
                               "OMP_NUM_THREADS":str(cores),"MKL_NUM_THREADS":str(cores),"PYTHONDONTWRITEBYTECODE":"1"})(entry)
        name = f"{stage}-{len(prior)+1:02d}"
        attempt = CONTROL / name
        with app.run(environment_name="main",detach=True):
            attempt.mkdir(exist_ok=False)
            issued = time.time()
            ticket = {"stage":stage,"attempt":name,"out_name":OUT,"out_id":out.object_id, "app_id":app.app_id,
                      "issued":issued,"expires":issued+secs+STARTUP,"startup":STARTUP,"timeout":secs,"gpu":gpu,
                      "cpu":cores,"ram_gib":ram,"maximum_compute_usd":str(bound),"image":image_id,"commit":COMMIT,
                      "driver_sha256":digest(RUN/"training_operation.py"),"approval_sha256":digest(RUN/"operator-approval.json"),
                      "manifest_sha256":APPROVAL["manifest_sha256"]}
            if locked:
                ticket.update(environment_lock_receipt_sha256=digest(RUN/"environment-lock-receipt.json"),license_authorization_sha256=digest(RUN/"license-authorization.json"),
                              locked_source_files={n:digest(RUN/n) for n in ["training_operation.py",*worker_files]})
            if stage in ("export","benchmark"):
                ticket.update(benchmark_driver_sha256=digest(RUN/"benchmark_arm.py"),benchmarks_sha256=digest(RUN/"bench-inputs/benchmarks.json"),
                              target_weight_metadata_sha256=digest(target_provenance))
            if stage=="benchmark":
                ticket["export_result_sha256"]=digest(CONTROL/"export-01/returned.json")
            publish(attempt/"intent.json",ticket)
            if stage in ("train","export","benchmark"):
                claim=json.dumps({"app_id":app.app_id,"stage":stage,"run_id":KEY,"manifest_sha256":APPROVAL["manifest_sha256"],
                                  "attempt":name,"intent_sha256":digest(attempt/"intent.json")},sort_keys=True).encode()+b"\n"
                with out.batch_upload(force=False) as transaction:
                    transaction.put_file(io.BytesIO(claim),"control/dispatch-claims/"+stage+".json")
            handle=fn.spawn(ticket)
            publish(attempt/"call.json",{"app_id":app.app_id,"call_id":handle.object_id,"stage":stage,"attempt":name,"recorded_at":time.time()})
            print(json.dumps(load(attempt/"call.json")),flush=True)
    if ack_only:
        return load(attempt/"call.json")
    def enforce_expiry():
        graph = handle.get_call_graph()
        if not graph or any(x.status.name not in {"SUCCESS","FAILURE","INIT_FAILURE","TERMINATED","TIMEOUT"} for x in graph):
            handle.cancel(terminate_containers=True)
            publish(attempt/"expiry-cancellation.json",{"call_id":handle.object_id,"utc_unix":time.time(),"expires":ticket["expires"]})
    stop_timer=threading.Timer(max(0,ticket["expires"]-time.time()), enforce_expiry)
    stop_timer.daemon=True; stop_timer.start()
    try:
        result=handle.get()
    except Exception as exc:
        # A client connection failure is not evidence that the physical worker stopped.
        publish(attempt/"get-error.json",{"call_id":handle.object_id,"error_type":type(exc).__name__,"error":str(exc)[:2400]})
        raise
    finally:
        stop_timer.cancel()
    publish(attempt/"returned.json",result)
    if stage=="preflight" and result["status"]=="trainer_input_verified":
        publish(CONTROL/"preflight-passed.json",result)
    if stage=="locked-input" and result["status"]=="isolated_input_verified":
        publish(CONTROL/"locked-input-passed.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"probes","trunk_hashes","fc_block_hashes"}}),flush=True)


if __name__ == "__main__":
    submit(sys.argv[1],ack_only="--ack-only" in sys.argv[2:])
