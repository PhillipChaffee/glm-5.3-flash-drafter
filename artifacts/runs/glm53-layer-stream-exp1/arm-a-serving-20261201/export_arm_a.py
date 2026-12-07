import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import modal

IMAGE_ID = "im-fCBjQGbNaxANP6uXkwNCfE"
VOLUME_NAME = "glm53-layer-stream-exp1-cache"
RUN_ID = "arm_a_followup_20261201_export_v1"
app = modal.App("glm53-exp1-arm-a-export")
volume = modal.Volume.from_name(VOLUME_NAME, version=2)
image = modal.Image.from_id(IMAGE_ID)


@app.function(image=image, cpu=4, memory=32768, timeout=600, retries=0, volumes={"/experiment": volume})
def export_arm_a():
    started = time.monotonic()
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    root = Path("/experiment")
    source = root / "checkpoints/A"
    reference = root / "vllm_drafters/G"
    destination = root / "vllm_drafters/A"
    if destination.exists():
        raise FileExistsError(destination)
    meta = json.loads((source / "resume_metadata.json").read_text())
    assert (meta["arm_name"], meta["step"], meta["tokens_seen"], meta["feature_slot_ids"]) == (
        "A", 1956, 250001, ["M43", "M44", "M45"]
    )
    cfg = json.loads((reference / "config.json").read_text())
    assert cfg["architectures"] == ["Qwen3DSparkModel"] and cfg["confidence_head_with_markov"]
    assert cfg["dflash_config"]["target_layer_ids"] == [41, 42, 43]
    cfg["dflash_config"]["target_layer_ids"] = [42, 43, 44]

    payload = torch.load(source / "checkpoint.pt", weights_only=True, mmap=True, map_location="cpu")
    assert (payload["step"], payload["tokens_seen"]) == (meta["step"], meta["tokens_seen"])
    state = payload.pop("model_state_dict")
    del payload
    frozen = {"embed_tokens.weight", "lm_head.weight", "teacher_norm.weight"}
    rename = {
        "markov_w1.weight": "markov_head.markov_w1.weight",
        "markov_w2.weight": "markov_head.markov_w2.weight",
        "confidence_head.weight": "confidence_head.proj.weight",
        "confidence_head.bias": "confidence_head.proj.bias",
    }
    tensors = {
        rename.get(k, k): value.detach().to(torch.float32 if k.startswith("confidence_head.") else torch.bfloat16).contiguous()
        for k, value in state.items() if k not in frozen
    }
    with safe_open(reference / "model.safetensors", framework="pt", device="cpu") as ref:
        assert set(ref.keys()) == set(tensors), (set(ref.keys()) - set(tensors), set(tensors) - set(ref.keys()))
        for key, tensor in tensors.items():
            s = ref.get_slice(key)
            assert list(tensor.shape) == s.get_shape(), key
            assert s.get_dtype() == {torch.bfloat16: "BF16", torch.float32: "F32"}[tensor.dtype], key
        assert not torch.equal(ref.get_tensor("fc.weight"), tensors["fc.weight"]), "A and G projections are identical"
    assert tuple(tensors["fc.weight"].shape) == (4096, 12288)
    assert tuple(tensors["confidence_head.proj.weight"].shape) == (1, 4352)

    tmp = Path(tempfile.mkdtemp(prefix=".A-arm-a-followup-", dir=destination.parent))
    try:
        weights = tmp / "model.safetensors"
        save_file(tensors, str(weights))
        (tmp / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        with safe_open(weights, framework="pt", device="cpu") as exported:
            assert set(exported.keys()) == set(tensors)
            for name, tensor in tensors.items():
                assert torch.equal(exported.get_tensor(name), tensor), name
        with weights.open("rb") as fp:
            sha = hashlib.file_digest(fp, "sha256").hexdigest()
        nbytes = sum(f.stat().st_size for f in tmp.iterdir())
        tmp.rename(destination)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    volume.commit()
    return dict(run_id=RUN_ID, source=str(source), output=str(destination), verified_tensors=len(tensors),
                model_sha256=sha, image_id=IMAGE_ID, written_bytes=nbytes, elapsed_seconds=time.monotonic()-started,
                target_layer_ids=cfg["dflash_config"]["target_layer_ids"], checkpoint=meta)


@app.local_entrypoint()
def main(budget_file: str, out: str):
    from glm_flash_drafter.budget import (
        BudgetLedger, CPU_CORE_HOURLY_RATE_USD, DEFAULT_EXPERIMENT_ID,
        MODAL_TOPOLOGIES, RAM_GIB_HOURLY_RATE_USD, StageTopology,
    )

    path = Path(out)
    assert not path.exists() and Path(budget_file).is_file()
    rate = 4 * CPU_CORE_HOURLY_RATE_USD + 32 * RAM_GIB_HOURLY_RATE_USD
    stage = "stage_4_export_cpu"
    MODAL_TOPOLOGIES[stage] = StageTopology(stage, "cpu", 0, rate)
    ledger = BudgetLedger(Path(budget_file))
    ledger.reserve_run(RUN_ID, stage, 0.42, experiment_id=DEFAULT_EXPERIMENT_ID)
    receipt = export_arm_a.remote()
    storage = receipt["written_bytes"] / 2**30
    cpu_usd = rate * receipt["elapsed_seconds"] / 3600
    receipt.update(storage_gib=storage, estimated_cpu_ram_usd=cpu_usd)
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    ledger.record_actual(RUN_ID, receipt["elapsed_seconds"], 0., cpu_usd, storage, experiment_id=DEFAULT_EXPERIMENT_ID)
    print(json.dumps(receipt))
