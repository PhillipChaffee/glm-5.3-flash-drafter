import hashlib
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

import modal

IMAGE_ID = "im-fCBjQGbNaxANP6uXkwNCfE"
EXPERIMENT = "glm53-layer-stream-exp1"
FOLLOWUP = "arm-a-serving-20261201"
RUN_ID = "arm_a_followup_20261201_gpu_v1"
HARD_TIMEOUT_S = 5460
GPU_RESERVATION = 29.60
CPUS, RAM_GIB = 8, 64
BUCKETS = ("code", "chat", "long_context_4k_48k")
CONCURRENCIES = (1, 4, 16, 32)
ENGINES = ("target_only", "native_mtp", "A", "B", "G")
app = modal.App("glm53-exp1-arm-a-serving")
vol = modal.Volume.from_name(EXPERIMENT + "-cache", version=2)
weights = modal.Volume.from_name("glm-serve-weights").read_only()
image = modal.Image.from_id(IMAGE_ID).add_local_python_source("gpu", "glm_flash_drafter")
if modal.is_local():
    image = image.add_local_file(Path.cwd() / "gpu/requirements-gpu.in", "/root/gpu/requirements-gpu.in")


def save_json(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


class ObservedRequests:
    def __init__(self, engine):
        self.engine = engine
        self.outputs = []

    def generate(self, **kwargs):
        outputs = self.engine.generate(**kwargs, use_tqdm=False)
        if len(outputs) != len(kwargs["prompts"]):
            raise RuntimeError("vLLM returned a different number of requests than submitted")
        self.outputs.extend(outputs)
        return outputs


def run_engine_pass(stage, vllm, engine_name, spec, prompts, round_no):
    def measure(engine):
        from collections import Counter
        from struct import pack

        wrapper = ObservedRequests(engine)
        warmup = engine.generate(prompts=[{"prompt_token_ids": [501, 503, 505, 507]}],
                                 sampling_params=vllm.SamplingParams(temperature=0, max_tokens=8),
                                 use_tqdm=False)
        assert warmup[0].outputs[0].token_ids
        rows = []
        for bucket in BUCKETS:
            for concurrency in CONCURRENCIES:
                wrapper.outputs.clear()
                ntokens, elapsed, cycles = stage._measure_engine_batch(
                    wrapper, vllm, prompts[bucket], concurrency=concurrency, max_new_tokens=64, block_size=8
                )
                lengths, digests, finishes = [], [], Counter()
                for out, inp in zip(wrapper.outputs, prompts[bucket], strict=True):
                    ids, finish, _ = stage._extract_generated_tokens(out)
                    if not out.finished or finish not in {"length", "stop"} or not 0 < len(ids) <= 64:
                        raise ValueError(f"Invalid completion for {engine_name}: {finish}, length {len(ids)}")
                    if list(out.prompt_token_ids) != inp:
                        raise ValueError("Output does not match the submitted prompt IDs")
                    lengths.append(len(ids))
                    finishes[finish] += 1
                    digests.append(hashlib.sha256(pack(f"<{len(ids)}I", *ids)).hexdigest())
                assert sum(lengths) == ntokens and len(lengths) == 32 and elapsed > 0
                rows.append(dict(engine=engine_name, round=round_no, bucket=bucket, concurrency=concurrency,
                                 generated_tokens=ntokens, elapsed_seconds=elapsed, tokens_per_second=ntokens/elapsed,
                                 prompt_count=len(lengths), finish_reasons=dict(finishes),
                                 output_digests=digests, token_counts=lengths, recorded_cycles=len(cycles)))
        return rows
    return stage._run_with_vllm_engine(vllm, model_path=stage.DEFAULT_TARGET_MODEL_PATH, speculative_config=spec, fn=measure)


def throughput(rows, arm, round_no=None):
    match = [r for r in rows if r["engine"] == arm and (round_no is None or r["round"] == round_no)]
    return sum(r["generated_tokens"] for r in match) / sum(r["elapsed_seconds"] for r in match)


@app.function(image=image, gpu="H200:4", cpu=CPUS, memory=RAM_GIB*1024, timeout=HARD_TIMEOUT_S,
              retries=0, max_containers=1, scaledown_window=2,
              volumes={"/experiment": vol, "/weights": weights})
def qualify_and_benchmark(a_sha256: str):
    started = time.monotonic()
    root = Path("/experiment")
    run_dir = root / "benchmarks" / FOLLOWUP / RUN_ID
    run_dir.mkdir(parents=True, exist_ok=False)
    result = {"run_id": RUN_ID, "image_id": IMAGE_ID, "status": "preflight", "rows": [], "passes": []}
    try:
        import torch
        import vllm
        from glm_flash_drafter.features import CANONICAL_ARMS
        from gpu.modal_workers import stage4_vllm as stage

        assert vllm.__version__ == "0.34.0", vllm.__version__
        result.update(vllm=vllm.__version__, torch=str(torch.__version__), cuda=torch.version.cuda,
                      cpu_count=os.cpu_count(), host_uptime=subprocess.check_output(["uptime"], text=True).strip(),
                      gpus=subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total",
                                                    "--format=csv,noheader"], text=True).splitlines())
        assert len(result["gpus"]) == 4 and all("H200" in s for s in result["gpus"]), result["gpus"]
        prompt_dir = root / "prompts_balanced"
        prompts = stage._load_bucket_prompts(prompt_dir, BUCKETS, 32)
        assert all(len(bucket) == 32 and all(0 < len(p) <= 40960 - 64 for p in bucket) for bucket in prompts.values())
        result["inputs"] = {k: {"count": len(v), "min_len":min(map(len,v)), "max_len":max(map(len,v)),
                                 "sha256": hashlib.sha256((prompt_dir / (k+".jsonl")).read_bytes()).hexdigest()}
                            for k,v in prompts.items()}
        configs = {"target_only":None, "native_mtp":{"method":"glm5_next_mtp","num_speculative_tokens":1}}
        for arm in ("A","B","G"):
            fc = CANONICAL_ARMS[arm]
            cfg = json.loads((root / "vllm_drafters" / arm / "config.json").read_text())
            assert cfg["dflash_config"]["target_layer_ids"] == list(fc.decoder_indices)
            configs[arm] = stage._build_dspark_spec_config(stage.serialize_feature_set(fc), stage.DEFAULT_CHECKPOINTS_DIR, 8)
        with (root / "vllm_drafters/A/model.safetensors").open("rb") as fp:
            assert hashlib.file_digest(fp,"sha256").hexdigest() == a_sha256
        result.update(configs=configs, a_model_sha256=a_sha256, status="qualifying")
        save_json(run_dir/"progress.json", {k:v for k,v in result.items() if k!="rows"})
        vol.commit()
        print("Running Arm A rollback qualification", flush=True)
        gate = stage._execute_gate4a_rollback(finalists=[stage.serialize_feature_set(CANONICAL_ARMS["A"])],
                                              requires_custom_separate_stream_hook=False, run_id=RUN_ID+"_rollback")
        result["rollback"] = gate
        save_json(run_dir/"gate4a.json", gate)
        vol.commit()
        if not (gate["all_passed"] and gate["total_cases"] == gate["passed_cases"] == 25
                and gate["finalists"] == ["A"] and not gate["failed_cases"]):
            raise ValueError(f"Arm A failed rollback qualification: {gate['failed_cases']}")
        result["status"] = "benchmarking"
        print("Arm A passed 25 rollback cases. Starting timed comparison.", flush=True)

        def round_of_passes(number, order):
            for arm in order:
                t0 = time.monotonic()
                rows = run_engine_pass(stage, vllm, arm, configs[arm], prompts, number)
                assert len(rows) == len(BUCKETS)*len(CONCURRENCIES)
                result["rows"].extend(rows)
                result["passes"].append({"engine":arm,"round":number,"service_seconds":time.monotonic()-t0,
                                         "tokens_per_second":throughput(rows,arm)})
                save_json(run_dir / f"round-{number}-{arm}.json", rows)
                save_json(run_dir / "progress.json", {"status":"benchmarking", "passed_rollback":25,
                                                       "passes":result["passes"], "elapsed_seconds":time.monotonic()-started})
                vol.commit()
                print(f"Completed round {number}, {arm}: {throughput(rows,arm):.3f} output tok/s", flush=True)

        round_of_passes(1, ENGINES)
        round_of_passes(2, reversed(ENGINES))
        candidates = []
        for other in ("B","G"):
            ratios = [throughput(result["rows"],"A",n)/throughput(result["rows"],other,n) for n in (1,2)]
            overall = throughput(result["rows"],"A") / throughput(result["rows"],other)
            if abs(overall-1) <= .01 or min(ratios) <= 1 <= max(ratios):
                candidates.append(other)
        result["repeat_comparators"] = candidates
        if candidates:
            arms = ["A", *candidates]
            for n in (3,4,5):
                max_elapsed = sum(max(p["service_seconds"] for p in result["passes"] if p["engine"] == a) for a in arms)
                if time.monotonic()-started+1.08*max_elapsed+45 > HARD_TIMEOUT_S:
                    result["repeat_stop_reason"] = "Insufficient reserved time for another complete paired round"
                    break
                sequence = arms[(n-3)%len(arms):] + arms[:(n-3)%len(arms)]
                round_of_passes(n, sequence if n%2 else reversed(sequence))
        result["status"] = "complete"
    except Exception:
        result.update(status="failed", error=traceback.format_exc())
    result["elapsed_seconds"] = time.monotonic()-started
    save_json(run_dir / "result.json", result)
    vol.commit()
    return result


@app.local_entrypoint()
def main(budget_file: str, out_dir: str):
    from glm_flash_drafter.budget import BudgetLedger, CPU_CORE_HOURLY_RATE_USD, RAM_GIB_HOURLY_RATE_USD

    out, budget = Path(out_dir), Path(budget_file)
    assert budget.is_file() and not (out / "submission.json").exists()
    exported = json.loads((out/"export.json").read_text())
    assert exported["verified_tensors"] and exported["target_layer_ids"] == [42,43,44]
    ledger = BudgetLedger(budget)
    reserved_seconds = ledger.reserve_run(RUN_ID, "stage_4", GPU_RESERVATION, experiment_id=EXPERIMENT)
    assert HARD_TIMEOUT_S < reserved_seconds
    call = qualify_and_benchmark.spawn(exported["model_sha256"])
    save_json(out/"submission.json", {"app_id":app.app_id, "call_id":call.object_id, "run_id":RUN_ID,
                                      "reservation_usd":GPU_RESERVATION, "hard_timeout_s":HARD_TIMEOUT_S})
    print(f"GPU submitted: app={app.app_id} call={call.object_id}", flush=True)
    result = call.get()
    save_json(out / "result.json", result)
    if "rollback" in result:
        save_json(out/"gate4a.json", result["rollback"])
    from glm_flash_drafter.budget import MODAL_TOPOLOGIES
    hours = result["elapsed_seconds"]/3600
    gpu = hours*MODAL_TOPOLOGIES["stage_4"].hourly_rate_usd
    host = hours*(CPUS*CPU_CORE_HOURLY_RATE_USD + RAM_GIB*RAM_GIB_HOURLY_RATE_USD)
    ledger.record_actual(RUN_ID, hours*3600, gpu, host, experiment_id=EXPERIMENT)
    save_json(out/"compute_receipt.json", {"run_id":RUN_ID,"elapsed_seconds":hours*3600,"gpu_usd":gpu,
                                          "cpu_ram_usd":host,"budget_summary":ledger.summary().to_dict()})
    if result["status"] != "complete":
        raise RuntimeError(result.get("error", result["status"]))
    print(f"Saved {len(result['rows'])} timing rows to {out}; measured compute ${gpu+host:.2f}.",flush=True)
