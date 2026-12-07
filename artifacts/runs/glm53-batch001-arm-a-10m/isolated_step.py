"""Entry point for the locked interpreter. Volume commits are performed by the host process."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path


class VolumeCommits:
    def commit(self):
        print(json.dumps({"locked_trainer_event":"commit"}),flush=True)
        if sys.stdin.readline().strip()!="committed":
            raise RuntimeError("Host did not confirm the volume commit")


def check_input(ticket,volume,call):
    import torch
    import training_operation as op
    from glm_flash_drafter.features import CANONICAL_ARMS
    from gpu.modal_workers import stage3_train as trainer
    from gpu.modal_workers import stage3_checkpoint as checkpoint
    op.check(not torch.cuda.is_available() and ticket["gpu"] is None,"Input check must run on CPU")
    handoff=op.read(op.META/"handoff.json")
    frozen=op.check_frozen()
    reader=op.mounted_reader(op.CORPUS,CANONICAL_ARMS["A"])
    records=op.read(op.CORPUS/"native-capture.json")["records"]
    probes={}
    for group in ("pilot-followup","shard-09"):
        idx=handoff["probes"][group];sample=reader.read_sample(idx);row=records[idx]
        counted=sum(sum(block.valid_mask) for block in trainer._extract_anchor_blocks(sample))
        op.check(counted==row["output_len"] and sample.token_ids[-1]==row["terminal_label"] and
                 sample.loss_mask==(0,)*row["prompt_len"]+(1,)*row["output_len"], "Different real training masks on locked image")
        probes[group]={"turn_id":sample.record_id,"positions":counted,"file_sha256":row["file_sha256"]}
    reader.close();checkpoint._sync_directory(op.OUTPUT/"control")
    result={"status":"isolated_input_verified","call_id":call,"manifest_sha256":reader.manifest_sha256,"image_id":ticket["image"],
            "site_packages_sha256":op.read(op.META/"environment-lock-receipt.json")["site_packages_sha256"],"frozen_sha256":frozen,"torch":str(torch.__version__),"probes":probes}
    op.save(op.OUTPUT/"control/isolated-input.json",result);volume.commit()
    return result


def main():
    if not sys.flags.isolated or not sys.dont_write_bytecode or sys.prefix!="/opt/arm-a-trainer" or importlib.util.find_spec("modal") is not None:
        raise RuntimeError("Model interpreter is not isolated from the provider SDK")
    sys.path.insert(0,"/root")
    import training_operation as op
    row=json.loads(sys.stdin.readline()); t=row["ticket"]; call=row["call_id"];volume=VolumeCommits()
    lock=op.read(op.META/"environment-lock-receipt.json")
    op.check(lock["passed"] and lock["image_id"]==t["image"] and
             lock["lockfile_sha256"]==op.sha(Path("/opt/glm-lock/arm-a-trainer/pylock.toml")) and
             lock["site_packages_sha256"]==op.read(Path("/opt/glm-runtime-build.json"))["site_packages_sha256"] and
             lock["license_authorization_sha256"]==op.sha(op.META/"license-authorization.json") and
             t["environment_lock_receipt_sha256"]==op.sha(op.META/"environment-lock-receipt.json"),"Package identity is not the CPU-attested image")
    if t["stage"]=="locked-input":
        result=check_input(t,volume,call)
    elif t["stage"]=="train":
        from train_arm import train
        result=train(t,volume,call)
    elif t["stage"]=="export":
        from benchmark_arm import export
        result=export(t,volume,call)
    else:raise RuntimeError("Unrecognized locked model operation")
    print(json.dumps({"locked_trainer_event":"result","result":result},allow_nan=False),flush=True)


if __name__=="__main__":
    main()
