"""Execute the qualified Arm A optimizer and persist progress under its fixed milestone."""

import hashlib
import json
import math
import time

import training_operation as op


def train(ticket, volume, call):
    import torch
    from glm_flash_drafter.features import CANONICAL_ARMS
    from gpu.modal_workers import stage3_train as trainer
    from gpu.modal_workers.stage3_specs import serialize_feature_set

    start = time.monotonic()
    plan=op.read(op.META/"handoff.json")
    op.check(ticket["stage"] == "train" and ticket["gpu"] == "H200:1" and torch.cuda.device_count() == 1
             and "H200" in torch.cuda.get_device_name(0), "One real H200 is required")
    lock = op.read(op.META/"environment-lock-receipt.json")
    op.check(lock["image_id"] == ticket["image"] and lock["passed"] is True
             and op.sha(op.META/"environment-lock-receipt.json") == ticket["environment_lock_receipt_sha256"], "Different audited environment")
    proof = op.read(op.OUTPUT/"control/input-verified.json")
    op.check(proof["manifest_sha256"] == op.MANIFEST and proof["positions"] == 10004436 and proof["frozen_sha256"] == op.FROZEN, "Changed preflight")
    owner = {"call_id":call,"app_id":ticket["app_id"],"manifest_sha256":op.MANIFEST,"expires":ticket["expires"]}
    op.check(op.read(op.OUTPUT/"control/trainer-owner.json")==owner, "Another call holds the training checkpoint")
    trainer._EXPERIMENT_VOLUME = volume
    def open_mounted(path, features, runtime):
        return op.mounted_reader(path,features), runtime
    trainer._open_training_data = open_mounted
    torch.set_num_threads(ticket["cpu"])
    standard_decode=trainer._decode_sample_tensors
    last_input, raw = None, None
    def keep_frozen_input(runtime,sample,width):
        nonlocal last_input,raw
        if sample is not last_input:
            raw=standard_decode(runtime,sample,width)
            op.check(not any(t.requires_grad for t in raw),"Training must not cache a trainable projection")
            last_input=sample
        return raw
    trainer._decode_sample_tensors=keep_frozen_input
    last = 0.0
    standard_step = trainer._apply_pending_step
    standard_save = trainer._save_training_checkpoint
    def save_and_commit(*args,**kwargs):
        op.check_storage_headroom(10*2**30)
        saved = standard_save(*args,**kwargs)
        volume.commit()
        return saved
    trainer._save_training_checkpoint = save_and_commit
    standard_seal=trainer._snapshot_training_endpoint
    def seal_with_space(*args,**kwargs):
        op.check_storage_headroom(10*2**30)
        return standard_seal(*args,**kwargs)
    trainer._snapshot_training_endpoint=seal_with_space
    def report_step(ctx, pending, *, checkpoint):
        nonlocal last
        standard_step(ctx,pending,checkpoint=checkpoint)
        state = ctx.state
        op.check(math.isfinite(state.final_loss), "Nonfinite optimizer loss")
        now = time.monotonic()
        if state.step == 1 or state.step % ctx.train_cfg.checkpoint_every_steps == 0 or now-last >= 120 or state.tokens_seen == op.EXPOSURES:
            progress = {"call_id":call,"step":state.step,"tokens_seen":state.tokens_seen,"loss":state.final_loss,
                "next_cursor":[state.cursor_idx,state.block_idx,state.block_offset],"elapsed_seconds":now-start,"utc_unix":time.time(),
                "rolling_checkpoint_step":state.step//ctx.train_cfg.checkpoint_every_steps*ctx.train_cfg.checkpoint_every_steps,
                "manifest_sha256":plan["manifest_sha256"]}
            op.save(op.OUTPUT/"control/training-progress.json",progress)
            if state.step==1 or state.step%ctx.train_cfg.checkpoint_every_steps==0:
                op.save(op.OUTPUT/f"control/trace/step-{state.step:08d}.json",progress)
            volume.commit()
            print(json.dumps(progress),flush=True)
            last=now
    trainer._apply_pending_step = report_step
    op.save(op.OUTPUT/"control/trainer-started.json",{**owner,"utc_unix":time.time(),"device":torch.cuda.get_device_name(0),
            "torch":str(torch.__version__),"objective_sha256":trainer._objective_sha256(),"environment_lock_receipt_sha256":ticket["environment_lock_receipt_sha256"]})
    volume.commit()
    result = trainer._execute_stage3_train_arm(arm_name="A",serialized_slots=serialize_feature_set(CANONICAL_ARMS["A"]),
        cache_dir=str(op.CORPUS),checkpoints_root=str(op.OUTPUT/"checkpoints"),model_path=str(op.MODEL),run_id="batch001-arm-a-native-first-10m",
        stage="stage_3_h200",seed=42,learning_rate=0.0003,batch_size=16,grad_accum_steps=1,total_tokens=op.EXPOSURES,
        checkpoint_every_steps=500,pre_fc_slot_norm="none",split="train",verify_resume=True)
    op.check(result["status"]=="stopped_at_ceiling" and result["tokens_seen"]==op.EXPOSURES and result["step"]==78216
             and result["next_cursor"]=={"sample_index":3372,"block_index":88,"block_offset":7}
             and result["resume_verified"] and result["teacher_norm_frozen"], "Unexpected terminal checkpoint")
    result.update(call_id=call, utc_unix=time.time(),manifest_sha256=op.MANIFEST,
        training_stream_sha256=hashlib.sha256(json.dumps([op.MANIFEST,"train"],separators=(",",":")).encode()).hexdigest())
    op.save(op.OUTPUT/"control/training-result.json",result);volume.commit()
    return json.loads(json.dumps(result,allow_nan=False))
