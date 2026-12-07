"""Verify and export the named 10M checkpoint, then time matched greedy serving."""

import gc
import itertools
import json
import math
import os
import re
import struct
import time
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import training_operation as op

EXPORT = op.OUTPUT / "exports/10000000/A"
INPUT = Path("/root/bench-inputs")
MILESTONE = op.OUTPUT / "checkpoints/A/milestones/10000000"
BENCHMARKS_SHA256 = "108c033daf3afa37fac1c652378782cbd8cc893a6ccb1d2fa428a145e998b718"
BUCKETS = ("batch001_validation", "code", "chat", "long_context_4k_48k")
DRAFT_WIDTH = {"target_only": 0, "native_mtp": 1, "A": 8}
PROPOSED, ACCEPTED, CYCLES = (
    "vllm:spec_decode_num_" + key for key in ("draft_tokens", "accepted_tokens", "drafts")
)
METRICS = {PROPOSED, ACCEPTED, CYCLES}
SERVING_IMAGE = "im-B7BPxoyrBBSQDydFq40tJ3"
TARGET = {
    "repo_id": "zai-org/GLM-5.3-Flash",
    "revision": "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
    "path": str(op.MODEL),
    "config_sha256": "bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f",
    "weight_index_sha256": "3c3f40366a53c3fd7974b4eab7881a365a98c2a4329150befebab99fe7c18b05",
    "target_weight_metadata_sha256": "6974f46d7d3640dcf29ea755986e15e6b67cf3abd47fc6ec7a71c7bbc9fbbc17",
    "weight_check": "62 mounted shard sizes and pinned download metadata/LFS identities; not a rehash of weight data",
}


def json_sha(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def is_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def read_pinned_json(path, expected, error):
    raw = path.read_bytes()
    op.check(sha256(raw).hexdigest() == expected, error)
    return json.loads(raw)


def pinned_inputs(root):
    fixed = read_pinned_json(root / "benchmarks.json", BENCHMARKS_SHA256, "Changed benchmark configuration")
    for bucket in BUCKETS:
        op.check(op.sha(root / (bucket + ".jsonl")) == fixed["buckets"][bucket],
                 "Changed benchmark slot bytes/order: " + bucket)
    return fixed


def mounted_target():
    from gpu.modal_workers.calibration_engine import _verify_weights

    _verify_weights(op.MODEL, op.META)
    evidence = op.META/"target-weight-metadata.json"
    observed = {**TARGET, "revision": op.read(evidence)["model_pin"], "target_weight_metadata_sha256": op.sha(evidence),
                "config_sha256": op.sha(op.MODEL/"config.json"), "weight_index_sha256": op.sha(op.MODEL/"model.safetensors.index.json")}
    op.check(observed == TARGET, "Different qualified target")
    return observed


def check_ticket(ticket, stage):
    op.check(ticket["stage"] == stage and ticket["manifest_sha256"] == op.MANIFEST
             and ticket["benchmarks_sha256"] == BENCHMARKS_SHA256
             and ticket["benchmark_driver_sha256"] == op.sha(Path(__file__)), "Different benchmark ticket or driver")
    if stage == "benchmark":
        op.check(ticket["image"] == SERVING_IMAGE and ticket["target_weight_metadata_sha256"] == TARGET["target_weight_metadata_sha256"],
                 "Different serving image or target weight evidence")


def check_training_result(trained):
    op.check(trained["status"] == "stopped_at_ceiling" and trained["arm_name"] == "A"
             and trained["manifest_sha256"] == op.MANIFEST and trained["resume_verified"] is True
             and trained["step"] == 78216 and trained["tokens_seen"] == op.EXPOSURES
             and trained["next_cursor"] == {"sample_index": 3372, "block_index": 88, "block_offset": 7}
             and trained["milestone_dir"] == str(MILESTONE)
             and trained["training_stream_sha256"] == json_sha([op.MANIFEST, "train"]),
             "Different sealed Arm A training milestone")


def checkpoint_binding(trained, exported):
    check_training_result(trained)
    op.check(exported["status"] == "verified_export" and exported["milestone"] == op.EXPOSURES
             and exported["step"] == trained["step"] and exported["verified_tensors"] == 62
             and exported["model_path"] == str(EXPORT) and exported["manifest_sha256"] == op.MANIFEST
             and exported["training_call_id"] == trained["call_id"]
             and exported["training_stream_sha256"] == trained["training_stream_sha256"]
             and ("checkpoint_sha256" not in trained or trained["checkpoint_sha256"] == exported["checkpoint_sha256"])
             and all(is_sha(exported[k]) for k in ("checkpoint_sha256", "model_sha256", "export_config_sha256")),
             "Different checkpoint, export or training call")
    return {k: exported[k] for k in ("checkpoint_sha256", "model_sha256", "export_config_sha256",
                                      "manifest_sha256", "training_stream_sha256", "milestone", "step",
                                      "training_call_id")} | {"export_call_id": exported["call_id"]}


def verify_mounted_checkpoint(binding):
    op.check((MILESTONE/".sealed-endpoint").is_file() and op.sha(MILESTONE/"checkpoint.pt") == binding["checkpoint_sha256"]
             and op.sha(EXPORT/"model.safetensors") == binding["model_sha256"]
             and op.sha(EXPORT/"config.json") == binding["export_config_sha256"], "Different checkpoint or mounted export")


def export(ticket, volume, call):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from glm_flash_drafter.features import CANONICAL_ARMS
    from gpu.modal_workers.stage3_checkpoint import evaluation_checkpoint_weights

    check_ticket(ticket, "export")
    trained = op.read(op.OUTPUT/"control/training-result.json")
    check_training_result(trained)
    ckdir, meta, state = evaluation_checkpoint_weights(op.OUTPUT/"checkpoints/A",torch,CANONICAL_ARMS["A"],"none",op.EXPOSURES)
    op.check(meta.step==78216 and list(meta.feature_slot_ids)==["M43","M44","M45"],"Wrong milestone slots or step")
    bound = torch.load(ckdir/"checkpoint.pt",map_location="cpu",weights_only=True,mmap=True)
    op.check((bound["sample_index"],bound["block_index"],bound["block_offset"])==(3372,88,7) and
             bound["training_stream_sha256"]==trained["training_stream_sha256"] and bool(bound["optimizer_state_dict"]["state"]),"Invalid sealed cursor or optimizer")
    del bound
    frozen = {"embed_tokens.weight":"model.language_model.embed_tokens.weight","lm_head.weight":"lm_head.weight","teacher_norm.weight":"model.language_model.norm.weight"}
    for name, target in frozen.items():
        buf = state[name].detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        op.check(sha256(memoryview(buf)).hexdigest()==op.FROZEN[target],"Changed frozen tensor: "+name)
    prior = Path("/prior/vllm_drafters/A")
    cfg=op.read(prior/"config.json")
    op.check(cfg["dflash_config"]["target_layer_ids"]==[42,43,44] and cfg["architectures"]==["Qwen3DSparkModel"]
             and "glm53_usage_weighted_decoders" not in cfg and cfg["confidence_head_with_markov"],"Wrong serving template")
    cfg["target_layer_ids"]=[42,43,44]
    rename={"markov_w1.weight":"markov_head.markov_w1.weight","markov_w2.weight":"markov_head.markov_w2.weight",
            "confidence_head.weight":"confidence_head.proj.weight","confidence_head.bias":"confidence_head.proj.bias"}
    tensors={rename.get(k,k): v.detach().to(torch.float32 if k.startswith("confidence_head.") else torch.bfloat16).contiguous()
             for k,v in state.items() if k not in frozen}
    with safe_open(str(prior/"model.safetensors"),framework="pt",device="cpu") as ref:
        op.check(len(tensors)==62 and set(tensors)==set(ref.keys()),"Wrong serving tensor set")
        for k,v in tensors.items():
            s=ref.get_slice(k)
            op.check(s.get_shape()==list(v.shape) and s.get_dtype()=={torch.float32:"F32",torch.bfloat16:"BF16"}[v.dtype], "Wrong shape/dtype: "+k)
        op.check(not torch.equal(ref.get_tensor("fc.weight"),tensors["fc.weight"]),"This is the old export")
    op.check_storage_headroom(3*2**30)
    EXPORT.mkdir(parents=True,exist_ok=False)
    path=EXPORT/"model.safetensors"
    save_file(tensors,str(path));op.save(EXPORT/"config.json",cfg)
    with safe_open(str(path),framework="pt",device="cpu") as verified:
        op.check(set(verified.keys())==set(tensors) and all(torch.equal(v,verified.get_tensor(k)) for k,v in tensors.items()),"Export failed independent reopen")
    result={"status":"verified_export","call_id":call,"training_call_id":trained["call_id"],"milestone":op.EXPOSURES,"step":meta.step,
             "checkpoint_sha256":op.sha(ckdir/"checkpoint.pt"),"model_sha256":op.sha(path),"model_path":str(EXPORT),"verified_tensors":len(tensors),
            "export_config_sha256":op.sha(EXPORT/"config.json"),"benchmark_driver_sha256":ticket["benchmark_driver_sha256"],
             "training_stream_sha256":trained["training_stream_sha256"],"manifest_sha256":op.MANIFEST,"frozen_tensors_checked":len(frozen)}
    op.save(op.OUTPUT/"control/export-result.json",result);volume.commit();return result


def check_counter_snapshot(name, values):
    if name == "target_only" and values == {}:
        return
    op.check(set(values) == METRICS, f"{name}: missing or unexpected speculative counters: {sorted(METRICS ^ set(values))}")
    op.check(all(type(x) is int and x >= 0 for x in values.values()), f"{name}: invalid counter reading")
    p, a, n = (values[k] for k in (PROPOSED, ACCEPTED, CYCLES))
    # v0.34 counts a scheduled draft cycle even if its adjusted proposal count is zero.
    op.check(p <= n * DRAFT_WIDTH[name] and a <= p and (name != "target_only" or n == 0),
             f"{name}: impossible proposed/accepted/cycle reading")


def counters(engine, name):
    """The single data-parallel engine publishes one scalar per metric, not one per TP rank."""
    result = {}
    for metric in engine.get_metrics():
        if metric.name in METRICS:
            op.check(metric.name not in result and metric.labels == {"engine": "0", "model_name": str(op.MODEL)},
                     f"{name}: duplicate or foreign counter series: {metric.name}")
            result[metric.name] = getattr(metric, "value", None)
    check_counter_snapshot(name, result)
    return result


def counter_delta(name, before, after):
    for values in (before, after):
        check_counter_snapshot(name, values)
    op.check(before.keys() == after.keys(), f"{name}: counter series changed")
    delta = {k: after[k] - before[k] for k in before}
    if name == "target_only":
        op.check(not any(delta.values()), "Target-only produced speculative activity")
    else:
        p, a, n = (delta[k] for k in (PROPOSED, ACCEPTED, CYCLES))
        op.check(n > 0 and 0 < p <= n * DRAFT_WIDTH[name] and 0 <= a <= p,
                 f"{name}: invalid proposed/accepted/cycle deltas: {(p, a, n)}")
    return delta


def qualification_counters(engine):
    try:
        return counters(engine, "A")
    except ValueError:
        # The timed intervals already validated their counters. This snapshot only corroborates depth.
        return None


def completion(stage4, out, prompt, limit):
    op.check(out.finished and len(out.outputs) == 1 and list(out.prompt_token_ids) == prompt,
             "Incomplete, duplicate or misordered benchmark response")
    tokens, finish, stop = stage4._extract_generated_tokens(out)
    op.check(0 < len(tokens) <= limit and (finish == "stop" or finish == "length" and len(tokens) == limit)
             and out.outputs[0].stop_reason == stop and (stop is None or finish == "stop"),
             "Invalid benchmark token count or termination")
    return tokens, finish, stop


def token_digest(tokens):
    return sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


class SingleRequestSteps:
    """Observe vLLM scheduler verification counts while exactly one qualification request runs."""

    def __init__(self):
        self.seen = False
        self.attributable = True
        self.steps = []

    def record(self, scheduler_stats, iteration_stats, *, mm_cache_stats=None, engine_idx=0):
        if scheduler_stats is None:
            return
        self.seen = True
        stats = scheduler_stats.spec_decoding_stats
        if stats is not None and stats.num_drafts:
            if engine_idx != 0 or stats.num_drafts != 1:
                self.attributable = False
            else:
                self.steps.append([stats.num_draft_tokens, stats.num_accepted_tokens])

    def log(self):
        pass  # StatLoggerManager flushes its loggers periodically; this observer has no log.

    @contextmanager
    def observe(self, engine):
        loggers = getattr(getattr(engine.llm_engine, "logger_manager", None), "stat_loggers", None)
        if loggers is None:
            yield
            return
        op.check(not engine.llm_engine.has_unfinished_requests(), "Concurrent requests in depth probe")
        loggers.append(self)
        try:
            yield
        finally:
            loggers.remove(self)


def run_qualification_case(stage4, vllm, engine, case, speculative):
    prompt = stage4._build_qualification_prompt_tokens(case)
    stop = case.stop_token_id
    limit = 2 * case.verify_rows
    extra = {"extra_args": {"target_accepted_draft_tokens": case.accepted_draft_tokens,
                            "dsa_pool_slot": case.dsa_pool_slot}} if speculative else {}
    params = vllm.SamplingParams(temperature=case.temperature, top_p=case.top_p, max_tokens=limit,
                                 stop_token_ids=None if stop is None else [stop], **extra)
    def generate():
        out, = engine.generate(prompts=[{"prompt_token_ids": prompt}], sampling_params=params, use_tqdm=False)
        return completion(stage4, out, prompt, limit)
    steps = None
    if speculative:
        trace = SingleRequestSteps()
        before = qualification_counters(engine)
        with trace.observe(engine):
            tokens, finish, reason = generate()
        after = qualification_counters(engine)
        observed_totals = None if before is None or after is None else [after[k] - before[k] for k in (PROPOSED, ACCEPTED, CYCLES)]
        captured_totals = [sum(x[0] for x in trace.steps), sum(x[1] for x in trace.steps), len(trace.steps)]
        if trace.seen and trace.attributable and observed_totals == captured_totals:
            steps = trace.steps
    else:
        tokens, finish, reason = generate()
    observed = {"token_count": len(tokens), "output_sha256": token_digest(tokens), "finish": finish, "stop_reason": reason,
                "ends_with_requested_token": stop is not None and tokens[-1] == stop,
                "tokens_after_requested_token": stop is not None and stop in tokens[:-1]}
    return observed, steps


def qualification_verdict(case, target, arm, steps):
    """Flags are comparisons of observations; extra_args are requests, never evidence of a forced event."""
    width, accepted, stop = case.verify_rows - 1, case.accepted_draft_tokens, case.stop_token_id
    reached = []
    behavior_ok = True
    for out in (target, arm):
        n = out["token_count"]
        op.check(type(n) is int and 0 < n <= 2 * case.verify_rows and is_sha(out["output_sha256"])
                 and (out["finish"] == "stop" or (out["finish"] == "length" and n == 2 * case.verify_rows))
                 and (out["stop_reason"] is None or (type(out["stop_reason"]) is int and out["finish"] == "stop"))
                 and all(type(out[k]) is bool for k in ("ends_with_requested_token", "tokens_after_requested_token")),
                 f"Invalid qualification output: {case.case_id}")
        hit = None if stop is None else (not out["tokens_after_requested_token"] and out["finish"] == "stop" and
              (out["stop_reason"] == stop or (out["stop_reason"] is None and out["ends_with_requested_token"])))
        reached.append(hit)
        behavior_ok &= not out["tokens_after_requested_token"] and (not out["ends_with_requested_token"] or hit is True)
    same = None
    if case.temperature == 0:
        same = all(target[k] == arm[k] for k in ("token_count", "output_sha256"))
        behavior_ok &= same and reached[0] == reached[1] and all(target[k] == arm[k] for k in ("finish", "stop_reason"))
    matches = []
    if steps is not None:
        for i, (p, a) in enumerate(steps):
            op.check(type(p) is type(a) is int and 0 <= a <= p <= width, "Invalid single-request verification step")
            if (p, a) == (width, accepted):
                matches.append(i)
    return {"output_behavior_ok": behavior_ok, "greedy_tokens_equal": same,
            "target_requested_stop_reached": reached[0], "arm_a_requested_stop_reached": reached[1],
            "requested_depth_status": "not_instrumented" if steps is None else "observed" if matches else "unexercised",
            "requested_depth_step_indices": matches, "observed_rollback_depth": width - accepted if matches else None}


def measure_requests(vllm, stage4, engine, name, seqs, conc, config):
    params = vllm.SamplingParams(temperature=config["temperature"], top_p=config["top_p"], max_tokens=config["max_new_tokens"])
    collected = []
    before = counters(engine, name)
    start = time.monotonic()
    for batch in itertools.batched(seqs, conc):
        outputs = engine.generate(prompts=[{"prompt_token_ids": p} for p in batch], sampling_params=params, use_tqdm=False)
        op.check(len(outputs) == len(batch), "Lost benchmark request")
        collected.extend(outputs)
    seconds = time.monotonic() - start
    after = counters(engine, name)
    delta = counter_delta(name, before, after)
    lengths, hashes, finishes, stops = [], [], [], []
    for out, ids in zip(collected, seqs, strict=True):
        tokens, finish, stop = completion(stage4, out, ids, config["max_new_tokens"])
        lengths.append(len(tokens))
        hashes.append(token_digest(tokens))
        finishes.append(finish)
        stops.append(stop)
    op.check(math.isfinite(seconds) and seconds > 0, "Invalid elapsed time")
    return {"generated_tokens": sum(lengths), "elapsed_seconds": seconds, "output_tokens_per_second": sum(lengths)/seconds,
            "output_digests": hashes, "token_counts": lengths, "finish_reasons": finishes, "stop_reasons": stops,
            "counters_before": before, "counters_after": after, "counters": delta, "requests": len(seqs)}


def measure(vllm, stage4, engine, name, number, prompts, config):
    warm = engine.generate([{"prompt_token_ids": [501,503,505,507]}],
                           vllm.SamplingParams(temperature=0., max_tokens=8), use_tqdm=False)
    op.check(bool(warm[0].outputs[0].token_ids), "Empty warmup")
    return [{"round": number, "engine": name, "bucket": bucket, "concurrency": conc,
             **measure_requests(vllm, stage4, engine, name, prompts[bucket], conc, config)}
            for bucket in BUCKETS for conc in config["concurrencies"]]


def measure_validation_acceptance_by_domain(vllm, stage4, engine, name, prompts, config):
    result = {}
    tagged = list(zip(config["validation_domain_by_slot"], prompts["batch001_validation"], strict=True))
    for domain in ("code", "math", "stem", "chat"):
        count = config["validation_domain_counts"][domain]
        seqs = [ids for tag, ids in tagged if tag == domain]
        op.check(len(seqs) == count, "Different validation domain assignment: " + domain)
        row = measure_requests(vllm, stage4, engine, name, seqs, count, config)
        result[domain] = {k: row[k] for k in ("requests", "generated_tokens", "counters_before", "counters_after", "counters")}
    return result


def resolved_settings(engine):
    cfg = engine.llm_engine.vllm_config
    model, par, sched, spec = cfg.model_config, cfg.parallel_config, cfg.scheduler_config, cfg.speculative_config
    common = {"model": model.model, "model_type": model.hf_config.model_type, "dtype": str(model.dtype),
              "max_model_len": model.max_model_len, "tensor_parallel_size": par.tensor_parallel_size,
              "pipeline_parallel_size": par.pipeline_parallel_size, "data_parallel_size": par.data_parallel_size,
              "prefix_caching": cfg.cache_config.enable_prefix_caching, "log_stats": engine.llm_engine.log_stats,
              "max_num_seqs": sched.max_num_seqs, "max_num_batched_tokens": sched.max_num_batched_tokens,
              "chunked_prefill": sched.enable_chunked_prefill, "seed": model.seed, "enforce_eager": model.enforce_eager}
    draft = None if spec is None else {
        "method": spec.method, "width": spec.num_speculative_tokens, "model": spec.draft_model_config.model,
        "architectures": list(spec.draft_model_config.hf_config.architectures)}
    return {"common": common, "draft": draft}


def check_settings(name, settings, matched):
    common = settings["common"]
    op.check(common["model"] == str(op.MODEL) and common["model_type"] == "glm5_next" and common["max_model_len"] == 40960
             and (common["tensor_parallel_size"], common["pipeline_parallel_size"], common["data_parallel_size"]) == (4, 1, 1)
             and common["prefix_caching"] is False and common["log_stats"] is True and common["max_num_seqs"] >= 32
             and (matched is None or common == matched), "Unmatched target or resolved serving settings")
    expected = {"target_only": None,
                "native_mtp": {"method": "mtp", "width": 1, "model": str(op.MODEL), "architectures": ["Glm5NextMTPModel"]},
                "A": {"method": "dspark", "width": 8, "model": str(EXPORT), "architectures": ["Qwen3DSparkModel"]}}
    op.check(settings["draft"] == expected[name], "Wrong resolved speculative engine: " + name)


def benchmark(ticket):
    import modal
    import subprocess
    from glm_flash_drafter.serving_eval import build_gate4a_qualification_matrix
    from gpu.modal_workers.weighted_vllm_capture import capture_engine_kwargs, install_weighted_capture, verify_capture_workers
    volume,_=op.open_run(ticket)
    check_ticket(ticket, "benchmark")
    receipt = op.OUTPUT/"control/export-result.json"
    exported = read_pinned_json(receipt, ticket["export_result_sha256"], "Mounted export differs from the supervisor's verified receipt")
    binding = checkpoint_binding(op.read(op.OUTPUT/"control/training-result.json"), exported)
    verify_mounted_checkpoint(binding)
    config = pinned_inputs(INPUT)
    binding.update(target=mounted_target(), benchmarks_sha256=BENCHMARKS_SHA256, prompt_hashes=config["buckets"],
                   benchmark_driver_sha256=ticket["benchmark_driver_sha256"], export_result_sha256=ticket["export_result_sha256"],
                   image=ticket["image"], commit=ticket["commit"])
    patch=install_weighted_capture()
    import vllm
    from gpu.modal_workers import stage4_vllm as stage4
    op.check(vllm.__version__=="0.34.0","Unexpected serving implementation")
    gpus=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total","--format=csv,noheader"],text=True).splitlines()
    op.check(len(gpus)==4 and len({line.split(",")[1].strip() for line in gpus})==4
             and all("H200" in x for x in gpus),"Wrong benchmark node")
    prompts=stage4._load_bucket_prompts(INPUT,tuple(config["buckets"]),32)
    op.check(all(len(seqs)==32 and all(0 < len(ids) <= 40960-config["max_new_tokens"] for ids in seqs)
                 for seqs in prompts.values()),"Incomplete or truncated benchmark inputs")
    cases=build_gate4a_qualification_matrix();target_results={};rows=[];passes=[];gate=[];domains={};matched=None
    obs={"call_id":modal.current_function_call_id(),"gpus":gpus,"vllm":vllm.__version__,"patch":patch,"host_uptime":subprocess.check_output(["uptime"],text=True).strip(),
         "cpu_count":os.cpu_count(),**binding}
    for rnd,order in enumerate(config["rounds"],1):
        for name in order:
            kwargs={"model":str(op.MODEL),"tensor_parallel_size":4,"dtype":"auto","max_model_len":40960,
                    "disable_log_stats":False,"enable_prefix_caching":False}
            if name=="A":
                kwargs.update(capture_engine_kwargs("A",weighted=False))
                kwargs["speculative_config"]={"method":"dspark","num_speculative_tokens":8,"model":str(EXPORT)}
            if name=="native_mtp":kwargs["speculative_config"]={"method":"glm5_next_mtp","num_speculative_tokens":1}
            clock=time.monotonic();engine=vllm.LLM(**kwargs)
            try:
                settings = resolved_settings(engine)
                check_settings(name, settings, matched)
                matched = settings["common"]
                workers = verify_capture_workers(engine,"A",weighted=False) if name == "A" else None
                part=measure(vllm,stage4,engine,name,rnd,prompts,config)
                # Qualifications and domain probes run after the timed cells on this engine.
                if rnd==1 and name in {"target_only","A"}:
                    for case in cases:
                        out, steps = run_qualification_case(stage4, vllm, engine, case, name == "A")
                        if name == "target_only":
                            target_results[case.case_id] = out
                        else:
                            target = target_results[case.case_id]
                            gate.append({"requested": asdict(case), "target_only": target, "A": out,
                                         "single_request_verify_steps": steps,
                                         "observed": qualification_verdict(case,target,out,steps)})
                    if name == "A":
                        op.save(op.OUTPUT/"control/rollback-result.json",{**binding,"cases":gate});volume.commit()
                if rnd==2 and name in ("A","native_mtp"):
                    domains[name]=measure_validation_acceptance_by_domain(vllm,stage4,engine,name,prompts,config)
            finally:
                stage4._shutdown_vllm_engine(engine);del engine;gc.collect();stage4._release_gpu_memory()
            rows.extend(part);passes.append({"round":rnd,"engine":name,"wall_seconds":time.monotonic()-clock,
                                            "settings":settings,"capture_workers":workers})
            op.save(op.OUTPUT/f"control/bench-round-{rnd}-{name}.json",{**binding,"rows":part,"pass":passes[-1]})
            op.save(op.OUTPUT/"control/bench-progress.json",{"passes":passes,"rows":len(rows)});volume.commit()
            if rnd == 1 and name == "A":
                op.check(all(c["observed"]["output_behavior_ok"] for c in gate), "Qualification output behavior failed")
    op.check(len(rows)==96 and len(passes)==6 and len(gate)==len(cases)==25,"Incomplete matched benchmark")
    result={**obs,"status":"complete","rows":rows,"passes":passes,"qualification_cases":gate,
            "validation_domain_counters":domains,"test_requests":0}
    op.save(op.OUTPUT/"control/benchmark-result.json",result);volume.commit();return result
