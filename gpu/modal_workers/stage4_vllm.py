"""Modal Stage 4 vLLM rollback qualification and speedup benchmark worker."""

from __future__ import annotations

import gc
import importlib
import json
import os
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from glm_flash_drafter.budget import (
    DEFAULT_EXPERIMENT_ID,
    MODAL_TOPOLOGIES,
    BudgetLedger,
    GateLedger,
)
from glm_flash_drafter.features import (
    CANONICAL_ARMS,
    FeatureSet,
    FeatureSlot,
    StreamMode,
)
from glm_flash_drafter.serving_eval import (
    DEFAULT_BLOCK_SIZE,
    STAGE4_BENCHMARK_BUCKETS,
    STAGE4_CAPTURE_ATTRIBUTION_STEPS,
    STAGE4_CONCURRENCIES,
    STAGE4_INTERLEAVED_ROUNDS,
    STAGE4_MIN_PROMPTS_PER_BUCKET,
    AcceptanceBreakdown,
    BenchmarkPlan,
    CycleAcceptanceRecord,
    RollbackQualificationCase,
    build_gate4a_qualification_matrix,
    build_stage4_benchmark_plan,
    summarize_decoding_acceptance,
)
from gpu.modal_workers.common import (
    DEFAULT_TARGET_MODEL_PATH,
    EXPERIMENT_MOUNT_PATH,
    WEIGHTS_MOUNT_PATH,
    RunReceipt,
    build_modal_image,
    build_run_receipt,
    execute_budgeted_wave,
    get_experiment_volume,
    get_weights_volume,
    modal_gpu_spec,
)

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Sequence

APP_NAME = "glm53-layer-stream-exp1-stage4"
STAGE4_TOPOLOGY_KEY = "stage_4"
DEFAULT_ARTIFACTS_DIR = f"artifacts/runs/{DEFAULT_EXPERIMENT_ID}"
DEFAULT_FINALISTS_PATH = f"{DEFAULT_ARTIFACTS_DIR}/top2_finalists.json"
DEFAULT_BUDGET_FILE = f"{DEFAULT_ARTIFACTS_DIR}/budget.json"
DEFAULT_GATES_FILE = f"{DEFAULT_ARTIFACTS_DIR}/gates.json"
DEFAULT_GATE4A_REPORT_PATH = f"{DEFAULT_ARTIFACTS_DIR}/gate4a_rollback.json"
DEFAULT_STAGE4_REPORT_PATH = f"{DEFAULT_ARTIFACTS_DIR}/stage4_speedup_report.json"
DEFAULT_CHECKPOINTS_DIR = f"{EXPERIMENT_MOUNT_PATH}/checkpoints"
DEFAULT_PROMPTS_DIR = f"{EXPERIMENT_MOUNT_PATH}/stage4_prompts"
DEFAULT_GATE4A_ESTIMATED_USD = 25.0
DEFAULT_STAGE4_ESTIMATED_USD = 80.0
DEFAULT_MAX_NEW_TOKENS = 512

_VALID_STREAM_MODES: dict[str, StreamMode] = {
    "raw_mean": "raw_mean",
    "stream_0": "stream_0",
    "stream_1": "stream_1",
    "stream_2": "stream_2",
    "stream_3": "stream_3",
    "concat4": "concat4",
}


def _try_import_modal() -> types.ModuleType | None:
    try:
        return importlib.import_module("modal")
    except ImportError:
        return None


def _commit_volume(volume: object | None) -> None:
    commit = getattr(volume, "commit", None)
    if callable(commit):
        commit()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist a JSON report via a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _receipt_from_payload(payload: dict[str, Any]) -> RunReceipt:
    raw = payload["receipt"]
    return RunReceipt(
        run_id=str(raw["run_id"]),
        elapsed_seconds=float(raw["elapsed_seconds"]),
        gpu_usd=float(raw["gpu_usd"]),
        cpu_ram_usd=float(raw["cpu_ram_usd"]),
        incremental_volume_gib=float(raw.get("incremental_volume_gib", 0.0)),
    )


def _invoke_remote(
    remote_handle: object,
    timeout_s: int,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Dispatch a Modal function with bounded timeout or invoke an injected callable."""
    with_options = getattr(remote_handle, "with_options", None)
    if callable(with_options):
        result = with_options(timeout=timeout_s).remote(**kwargs)
        return cast("dict[str, Any]", result)
    callable_handle = cast("Callable[..., dict[str, Any]]", remote_handle)
    return callable_handle(**kwargs)


def _parse_slot_entry(entry: dict[str, Any], source_path: Path) -> FeatureSlot:
    mode_key = str(entry["stream_mode"])
    if mode_key not in _VALID_STREAM_MODES:
        message = f"Unsupported stream_mode {mode_key!r} in {source_path}."
        raise ValueError(message)
    return FeatureSlot(
        decoder_index=int(entry["decoder_index"]),
        stream_mode=_VALID_STREAM_MODES[mode_key],
        normalization=str(entry.get("normalization", "none")),
    )


def _parse_finalist_entry(entry: object, source_path: Path) -> FeatureSet:
    if isinstance(entry, str):
        arm = CANONICAL_ARMS.get(entry)
        if arm is None:
            message = f"Unknown canonical arm {entry!r} in {source_path}."
            raise ValueError(message)
        return arm
    if not isinstance(entry, dict):
        message = f"Unsupported finalist entry {entry!r} in {source_path}."
        raise TypeError(message)
    name = str(entry.get("name") or entry.get("arm") or "")
    raw_slots = entry.get("slots")
    if raw_slots is None:
        arm = CANONICAL_ARMS.get(name)
        if arm is None:
            message = f"Finalist {name!r} in {source_path} has no slots and is not canonical."
            raise ValueError(message)
        return arm
    if not isinstance(raw_slots, list) or not raw_slots:
        message = f"Finalist {name!r} in {source_path} must provide a non-empty slots list."
        raise ValueError(message)
    slots = tuple(_parse_slot_entry(slot, source_path) for slot in raw_slots)
    return FeatureSet(name=name, slots=slots)


def _require_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value < 1:
        message = f"{name} must be a positive integer, got {value!r}."
        raise ValueError(message)


def _arm_requires_separate_stream_hook(arm: dict[str, Any]) -> bool:
    """Return True when any slot in ``arm`` consumes a non-mean mHC stream."""
    return any(str(slot["stream_mode"]) != "raw_mean" for slot in arm["slots"])


def _validate_serialized_finalists(finalists: Sequence[dict[str, Any]]) -> None:
    """Validate that serialized finalists are non-empty and have unique arm names."""
    if not finalists:
        message = "finalists must be non-empty."
        raise ValueError(message)
    seen_names: set[str] = set()
    for arm in finalists:
        arm_name = str(arm.get("name", ""))
        if not arm_name:
            message = "Each finalist must specify a non-empty name."
            raise ValueError(message)
        if arm_name in seen_names:
            message = f"Duplicate finalist arm name {arm_name!r}."
            raise ValueError(message)
        seen_names.add(arm_name)


def load_finalist_feature_sets(finalists_path: Path) -> tuple[FeatureSet, ...]:
    """Load Stage 4 finalist feature sets from ``top2_finalists.json``.

    Accepts either a JSON object with a ``"finalists"`` list or a bare JSON list.
    Each entry may be a canonical arm name string, a dictionary referencing a
    canonical arm, or a dictionary with explicit ``name``/``arm`` and ``slots``.

    Args:
        finalists_path: Path to the finalists JSON file.

    Returns:
        Non-empty tuple of validated ``FeatureSet`` definitions with unique names.
    """
    raw = json.loads(finalists_path.read_text(encoding="utf-8"))
    entries = raw["finalists"] if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        message = f"Expected non-empty finalists list in {finalists_path}."
        raise ValueError(message)
    parsed: list[FeatureSet] = []
    seen_names: set[str] = set()
    for entry in entries:
        arm = _parse_finalist_entry(entry, finalists_path)
        if arm.name in seen_names:
            message = f"Duplicate finalist arm name {arm.name!r} in {finalists_path}."
            raise ValueError(message)
        seen_names.add(arm.name)
        parsed.append(arm)
    return tuple(parsed)


def serialize_feature_set(feature_set: FeatureSet) -> dict[str, Any]:
    """Serialize a ``FeatureSet`` into a JSON-safe payload for remote workers."""
    return {
        "name": feature_set.name,
        "projected_input_dim": feature_set.projected_input_dim,
        "slots": [
            {
                "decoder_index": slot.decoder_index,
                "stream_mode": slot.stream_mode,
                "normalization": slot.normalization,
                "slot_id": slot.slot_id,
            }
            for slot in feature_set.slots
        ],
    }


def _serialize_plan(plan: BenchmarkPlan) -> dict[str, Any]:
    return {
        "finalists": [serialize_feature_set(arm) for arm in plan.finalists],
        "requires_custom_separate_stream_hook": plan.requires_custom_separate_stream_hook,
        "buckets": list(plan.buckets),
        "min_prompts_per_bucket": plan.min_prompts_per_bucket,
        "interleaved_rounds": plan.interleaved_rounds,
        "concurrencies": list(plan.concurrencies),
        "capture_attribution_steps": list(plan.capture_attribution_steps),
        "use_forced_acceptance": plan.use_forced_acceptance,
    }


def _serialize_acceptance(breakdown: AcceptanceBreakdown) -> dict[str, Any]:
    return {
        "num_cycles": breakdown.num_cycles,
        "mean_accepted_draft": breakdown.mean_accepted_draft,
        "mean_committed_progress": breakdown.mean_committed_progress,
        "marginal_survival_by_pos": list(breakdown.marginal_survival_by_pos),
        "conditional_accept_by_pos": list(breakdown.conditional_accept_by_pos),
    }


def _build_qualification_prompt_tokens(case: RollbackQualificationCase) -> list[int]:
    """Build deterministic prompt token IDs of length ``case.context_len``."""
    base_token = 100 + case.dsa_pool_slot
    return [base_token + (idx % 64) for idx in range(case.context_len)]


def _extract_generated_tokens(output: object) -> tuple[tuple[int, ...], str, int | None]:
    """Extract token IDs, finish reason, and stop token ID from a vLLM request output."""
    outputs = getattr(output, "outputs", ())
    if not outputs:
        return (), "empty", None
    first = outputs[0]
    token_ids = tuple(int(tok) for tok in getattr(first, "token_ids", ()))
    finish_reason = str(getattr(first, "finish_reason", ""))
    stop_reason = getattr(first, "stop_reason", None)
    stop_token_id = int(stop_reason) if isinstance(stop_reason, int) else None
    return token_ids, finish_reason, stop_token_id


class _VllmEngine(Protocol):
    """Minimal structural interface for a vLLM ``LLM`` engine."""

    def generate(
        self,
        *,
        prompts: list[dict[str, list[int]]],
        sampling_params: object,
    ) -> list[object]: ...


def _shutdown_vllm_engine(engine: object) -> None:
    """Explicitly shut down a vLLM engine and destroy distributed model-parallel state."""
    shutdown = getattr(engine, "shutdown", None)
    if callable(shutdown):
        shutdown()
    else:
        llm_engine = getattr(engine, "llm_engine", None)
        engine_core = getattr(llm_engine, "engine_core", None)
        core_shutdown = getattr(engine_core, "shutdown", None)
        if callable(core_shutdown):
            core_shutdown()

    try:
        parallel_state = importlib.import_module("vllm.distributed.parallel_state")
    except ImportError:
        parallel_state = None
    if parallel_state is not None:
        for fn_name in ("destroy_model_parallel", "destroy_distributed_environment"):
            fn = getattr(parallel_state, fn_name, None)
            if callable(fn):
                fn()


def _release_gpu_memory() -> None:
    """Run garbage collection and clear the CUDA cache after all engine refs are dropped."""
    gc.collect()
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return
    cuda = getattr(torch, "cuda", None)
    is_available = getattr(cuda, "is_available", None)
    empty_cache = getattr(cuda, "empty_cache", None)
    if callable(is_available) and is_available() and callable(empty_cache):
        empty_cache()


def _run_with_vllm_engine[T](
    vllm: types.ModuleType,
    *,
    model_path: str,
    fn: Callable[[_VllmEngine], T],
    speculative_config: dict[str, Any] | None = None,
) -> T:
    """Create one vLLM engine, run ``fn``, drop all strong refs, then collect and flush CUDA."""
    engine = _create_vllm_engine(
        vllm,
        model_path=model_path,
        speculative_config=speculative_config,
    )
    try:
        return fn(engine)
    finally:
        _shutdown_vllm_engine(engine)
        del engine
        _release_gpu_memory()


def _has_tokens_after_stop(tokens: tuple[int, ...], stop_token_id: int) -> bool:
    """Return True if ``stop_token_id`` appears before the final generated token."""
    if stop_token_id not in tokens:
        return False
    return tokens.index(stop_token_id) != len(tokens) - 1


def _run_case_on_engine(
    engine: _VllmEngine,
    vllm: types.ModuleType,
    case: RollbackQualificationCase,
    *,
    is_speculative: bool,
) -> tuple[tuple[int, ...], str, int | None]:
    """Run one Gate 4a case past a single verification block on one engine."""
    prompt_token_ids = _build_qualification_prompt_tokens(case)
    stop_token_ids = [case.stop_token_id] if case.stop_token_id is not None else None
    post_rollback_max_tokens = 2 * case.verify_rows
    params_kwargs: dict[str, Any] = {
        "temperature": case.temperature,
        "top_p": case.top_p,
        "max_tokens": post_rollback_max_tokens,
        "stop_token_ids": stop_token_ids,
    }
    if is_speculative:
        params_kwargs["extra_args"] = {
            "target_accepted_draft_tokens": case.accepted_draft_tokens,
            "dsa_pool_slot": case.dsa_pool_slot,
        }
    sampling_params = vllm.SamplingParams(**params_kwargs)
    output = engine.generate(
        prompts=[{"prompt_token_ids": prompt_token_ids}],
        sampling_params=sampling_params,
    )[0]
    return _extract_generated_tokens(output)


def _evaluate_rollback_case(
    case: RollbackQualificationCase,
    target_result: tuple[tuple[int, ...], str, int | None],
    spec_result: tuple[tuple[int, ...], str, int | None],
) -> dict[str, Any]:
    """Compare target and speculative rollback outputs for one Gate 4a case."""
    target_tokens, target_finish, target_stop = target_result
    spec_tokens, spec_finish, spec_stop = spec_result

    greedy_parity = case.temperature > 0.0 or target_tokens == spec_tokens
    if case.stop_token_id is None:
        no_trailing_tokens = True
        stop_matched = True
    else:
        no_trailing_tokens = not _has_tokens_after_stop(spec_tokens, case.stop_token_id)
        spec_stopped = spec_stop == case.stop_token_id or case.stop_token_id in spec_tokens
        target_stopped = target_stop == case.stop_token_id or case.stop_token_id in target_tokens
        stop_parity = spec_stopped == target_stopped and spec_stop == target_stop
        stop_matched = spec_stopped and stop_parity and no_trailing_tokens

    non_empty = len(spec_tokens) > 0 and len(target_tokens) > 0
    passed = greedy_parity and stop_matched and non_empty
    return {
        "case_id": case.case_id,
        "verify_rows": case.verify_rows,
        "post_rollback_max_tokens": 2 * case.verify_rows,
        "accepted_draft_tokens": case.accepted_draft_tokens,
        "prefix_mod_4": case.prefix_mod_4,
        "context_len": case.context_len,
        "stop_token_id": case.stop_token_id,
        "dsa_pool_slot": case.dsa_pool_slot,
        "temperature": case.temperature,
        "top_p": case.top_p,
        "target_finish_reason": target_finish,
        "spec_finish_reason": spec_finish,
        "target_stop_token_id": target_stop,
        "spec_stop_token_id": spec_stop,
        "greedy_token_parity": greedy_parity,
        "no_trailing_tokens_after_stop": no_trailing_tokens,
        "stop_matched": stop_matched,
        "passed": passed,
    }


def _create_vllm_engine(
    vllm: types.ModuleType,
    *,
    model_path: str,
    speculative_config: dict[str, Any] | None = None,
) -> _VllmEngine:
    """Create a single-node 4xH200 vLLM engine for target or speculative execution."""
    kwargs: dict[str, Any] = {
        "model": model_path,
        "tensor_parallel_size": MODAL_TOPOLOGIES[STAGE4_TOPOLOGY_KEY].gpu_count,
        "dtype": "auto",
    }
    if speculative_config is not None:
        kwargs["speculative_config"] = speculative_config
    return cast("_VllmEngine", vllm.LLM(**kwargs))


def _execute_gate4a_rollback(  # noqa: PLR0913 - remote GPU worker configuration surface
    *,
    finalists: list[dict[str, Any]],
    requires_custom_separate_stream_hook: bool,
    run_id: str = "gate4a_rollback",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    checkpoints_dir: str = DEFAULT_CHECKPOINTS_DIR,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> dict[str, Any]:
    """GPU-only single-node 4xH200 Gate 4a vLLM rollback qualification worker."""
    _validate_serialized_finalists(finalists)
    _require_positive_int(block_size, "block_size")
    started = time.monotonic()
    cases = build_gate4a_qualification_matrix()
    vllm = importlib.import_module("vllm")

    case_results: list[dict[str, Any]] = []
    failed_cases: list[str] = []
    try:
        target_outcomes = _run_with_vllm_engine(
            vllm,
            model_path=model_path,
            fn=lambda target_llm: {
                case.case_id: _run_case_on_engine(target_llm, vllm, case, is_speculative=False)
                for case in cases
            },
        )
        for arm in finalists:
            arm_name = str(arm["name"])
            arm_hook = _arm_requires_separate_stream_hook(arm)
            spec_config: dict[str, Any] = {
                "method": "dspark_glm53",
                "model": f"{checkpoints_dir}/{arm_name}",
                "num_speculative_tokens": block_size,
                "separate_stream_hook": arm_hook,
                "slots": arm["slots"],
            }
            spec_outcomes = _run_with_vllm_engine(
                vllm,
                model_path=model_path,
                speculative_config=spec_config,
                fn=lambda spec_llm: {
                    case.case_id: _run_case_on_engine(spec_llm, vllm, case, is_speculative=True)
                    for case in cases
                },
            )
            for case in cases:
                outcome = _evaluate_rollback_case(
                    case,
                    target_outcomes[case.case_id],
                    spec_outcomes[case.case_id],
                )
                outcome["arm"] = arm_name
                outcome["separate_stream_hook"] = arm_hook
                case_results.append(outcome)
                if not outcome["passed"]:
                    failed_cases.append(f"{arm_name}:{case.case_id}")
    finally:
        _commit_volume(_EXPERIMENT_VOLUME)

    receipt = build_run_receipt(STAGE4_TOPOLOGY_KEY, run_id, time.monotonic() - started)
    return {
        "receipt": asdict(receipt),
        "stage": STAGE4_TOPOLOGY_KEY,
        "model_path": model_path,
        "requires_custom_separate_stream_hook": requires_custom_separate_stream_hook,
        "finalists": [str(arm["name"]) for arm in finalists],
        "cases_per_arm": len(cases),
        "total_cases": len(case_results),
        "passed_cases": len(case_results) - len(failed_cases),
        "failed_cases": failed_cases,
        "all_passed": len(failed_cases) == 0,
        "cases": case_results,
    }


def _load_bucket_prompts(
    prompts_dir: Path,
    buckets: Sequence[str],
    min_prompts_per_bucket: int,
) -> dict[str, list[list[int]]]:
    """Load prompt token ID lists for each Stage 4 benchmark bucket."""
    loaded: dict[str, list[list[int]]] = {}
    for bucket in buckets:
        bucket_file = prompts_dir / f"{bucket}.jsonl"
        if not bucket_file.is_file():
            message = f"Missing Stage 4 benchmark prompt file: {bucket_file}."
            raise FileNotFoundError(message)
        prompts: list[list[int]] = []
        with bucket_file.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                prompts.append([int(tok) for tok in entry["prompt_token_ids"]])
        if len(prompts) < min_prompts_per_bucket:
            message = (
                f"Bucket {bucket!r} has {len(prompts)} prompts; "
                f"expected at least {min_prompts_per_bucket}."
            )
            raise ValueError(message)
        loaded[bucket] = prompts
    return loaded


def _extract_cycle_records(
    output: object,
    block_size: int,
) -> list[CycleAcceptanceRecord]:
    """Extract natural per-cycle acceptance records attached to a vLLM output."""
    raw_cycles = getattr(output, "spec_decode_cycles", None)
    if not raw_cycles:
        return []
    return [
        CycleAcceptanceRecord(
            proposed_draft_tokens=int(raw.get("proposed_draft_tokens", block_size)),
            accepted_draft_tokens=int(raw["accepted_draft_tokens"]),
            stopped_on_accepted_token=bool(raw.get("stopped_on_accepted_token", False)),
        )
        for raw in raw_cycles
    ]


def _measure_engine_batch(  # noqa: PLR0913 - structured batch measurement parameters
    llm: _VllmEngine,
    vllm: types.ModuleType,
    prompts: Sequence[list[int]],
    *,
    concurrency: int,
    max_new_tokens: int,
    block_size: int,
) -> tuple[int, float, list[CycleAcceptanceRecord]]:
    """Run batched generation at ``concurrency`` and return tokens, elapsed seconds, and cycles."""
    sampling_params = vllm.SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_new_tokens,
    )
    total_tokens = 0
    cycles: list[CycleAcceptanceRecord] = []
    started = time.monotonic()
    for start in range(0, len(prompts), concurrency):
        batch = [{"prompt_token_ids": p} for p in prompts[start : start + concurrency]]
        outputs = llm.generate(prompts=batch, sampling_params=sampling_params)
        for output in outputs:
            token_ids, _, _ = _extract_generated_tokens(output)
            total_tokens += len(token_ids)
            cycles.extend(_extract_cycle_records(output, block_size))
    elapsed = max(1e-9, time.monotonic() - started)
    return total_tokens, elapsed, cycles


def _select_attributed_arm(
    finalists: Sequence[dict[str, Any]],
    *,
    requires_custom_separate_stream_hook: bool,
) -> dict[str, Any]:
    """Select the finalist arm used for 4-step capture-overhead attribution."""
    if requires_custom_separate_stream_hook:
        for arm in finalists:
            if _arm_requires_separate_stream_hook(arm):
                return arm
    return finalists[0]


def _measure_capture_attribution(  # noqa: PLR0913 - structured 4-step attribution parameters
    vllm: types.ModuleType,
    *,
    model_path: str,
    attributed_arm: dict[str, Any],
    checkpoints_dir: str,
    sample_prompts: Sequence[list[int]],
    max_new_tokens: int,
    block_size: int,
) -> dict[str, dict[str, float]]:
    """Run the 4-step Stage 4 capture-overhead attribution breakdown on one 4xH200 node."""
    arm_hook = _arm_requires_separate_stream_hook(attributed_arm)
    step_configs: dict[str, dict[str, Any] | None] = {
        "target_only": None,
        "target_plus_capture_hook": {
            "method": "capture_hook_only",
            "separate_stream_hook": arm_hook,
            "slots": attributed_arm["slots"],
        },
        "target_plus_feature_projection_transport": {
            "method": "feature_projection_transport_only",
            "model": f"{checkpoints_dir}/{attributed_arm['name']}",
            "separate_stream_hook": arm_hook,
            "slots": attributed_arm["slots"],
        },
        "full_speculative_decode": {
            "method": "dspark_glm53",
            "model": f"{checkpoints_dir}/{attributed_arm['name']}",
            "num_speculative_tokens": block_size,
            "separate_stream_hook": arm_hook,
            "slots": attributed_arm["slots"],
        },
    }
    attribution: dict[str, dict[str, float]] = {}
    baseline_tps = 0.0
    for step_name in STAGE4_CAPTURE_ATTRIBUTION_STEPS:
        tokens, elapsed, _ = _run_with_vllm_engine(
            vllm,
            model_path=model_path,
            speculative_config=step_configs[step_name],
            fn=lambda engine: _measure_engine_batch(
                engine,
                vllm,
                sample_prompts,
                concurrency=1,
                max_new_tokens=max_new_tokens,
                block_size=block_size,
            ),
        )
        tps = tokens / elapsed
        if step_name == "target_only":
            baseline_tps = tps
        overhead_pct = ((baseline_tps - tps) / baseline_tps * 100.0) if baseline_tps > 0.0 else 0.0
        attribution[step_name] = {
            "generated_tokens": float(tokens),
            "elapsed_seconds": elapsed,
            "tokens_per_second": tps,
            "overhead_vs_target_pct": overhead_pct,
        }
    return attribution


def _record_engine_bucket_pass(  # noqa: PLR0913 - structured single-engine pass parameters
    vllm: types.ModuleType,
    *,
    round_index: int,
    engine_name: str,
    engine: _VllmEngine,
    bucket_prompts: dict[str, list[list[int]]],
    concurrencies: Sequence[int],
    max_new_tokens: int,
    block_size: int,
    totals: dict[str, dict[str, float]],
    cycles_by_arm: dict[str, list[CycleAcceptanceRecord]],
) -> list[dict[str, Any]]:
    """Measure one engine across all buckets and concurrencies for a single round."""
    records: list[dict[str, Any]] = []
    for bucket, prompts in bucket_prompts.items():
        for concurrency in concurrencies:
            tokens, elapsed, cycles = _measure_engine_batch(
                engine,
                vllm,
                prompts,
                concurrency=concurrency,
                max_new_tokens=max_new_tokens,
                block_size=block_size,
            )
            totals[engine_name]["tokens"] += tokens
            totals[engine_name]["elapsed"] += elapsed
            if engine_name in cycles_by_arm:
                cycles_by_arm[engine_name].extend(cycles)
            records.append(
                {
                    "round": round_index,
                    "engine": engine_name,
                    "bucket": bucket,
                    "concurrency": concurrency,
                    "generated_tokens": tokens,
                    "elapsed_seconds": elapsed,
                    "tokens_per_second": tokens / elapsed,
                }
            )
    return records


def _summarize_interleaved_arms(
    arm_names: Sequence[str],
    totals: dict[str, dict[str, float]],
    cycles_by_arm: dict[str, list[CycleAcceptanceRecord]],
    block_size: int,
) -> dict[str, dict[str, Any]]:
    """Compute per-arm speedup and exact natural acceptance summaries."""
    target_elapsed = max(1e-9, totals["target_only"]["elapsed"])
    target_tps = totals["target_only"]["tokens"] / target_elapsed
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_name in arm_names:
        arm_elapsed = max(1e-9, totals[arm_name]["elapsed"])
        arm_tps = totals[arm_name]["tokens"] / arm_elapsed
        arm_cycles = cycles_by_arm[arm_name]
        if not arm_cycles:
            message = f"Finalist arm {arm_name!r} emitted zero natural acceptance cycles."
            raise RuntimeError(message)
        breakdown = summarize_decoding_acceptance(arm_cycles, block_size=block_size)
        arm_summaries[arm_name] = {
            "generated_tokens": int(totals[arm_name]["tokens"]),
            "elapsed_seconds": arm_elapsed,
            "tokens_per_second": arm_tps,
            "target_only_tokens_per_second": target_tps,
            "speedup_vs_target_only": (arm_tps / target_tps) if target_tps > 0.0 else 0.0,
            "acceptance": _serialize_acceptance(breakdown),
        }
    return arm_summaries


def _run_interleaved_rounds(  # noqa: PLR0913 - benchmark loop configuration
    vllm: types.ModuleType,
    *,
    model_path: str,
    engine_configs: Sequence[tuple[str, dict[str, Any] | None]],
    bucket_prompts: dict[str, list[list[int]]],
    concurrencies: Sequence[int],
    interleaved_rounds: int,
    max_new_tokens: int,
    block_size: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run interleaved single-node rounds sequentially with at most one live engine."""
    arm_names = tuple(name for name, cfg in engine_configs if cfg is not None)
    round_records: list[dict[str, Any]] = []
    totals: dict[str, dict[str, float]] = {
        name: {"tokens": 0.0, "elapsed": 0.0} for name, _ in engine_configs
    }
    cycles_by_arm: dict[str, list[CycleAcceptanceRecord]] = {name: [] for name in arm_names}

    engine_items = list(engine_configs)
    for round_index in range(interleaved_rounds):
        order = engine_items if round_index % 2 == 0 else list(reversed(engine_items))
        for engine_name, spec_config in order:

            def _run_pass(
                engine: _VllmEngine,
                *,
                r_idx: int = round_index,
                e_name: str = engine_name,
            ) -> list[dict[str, Any]]:
                return _record_engine_bucket_pass(
                    vllm,
                    round_index=r_idx,
                    engine_name=e_name,
                    engine=engine,
                    bucket_prompts=bucket_prompts,
                    concurrencies=concurrencies,
                    max_new_tokens=max_new_tokens,
                    block_size=block_size,
                    totals=totals,
                    cycles_by_arm=cycles_by_arm,
                )

            round_records.extend(
                _run_with_vllm_engine(
                    vllm,
                    model_path=model_path,
                    speculative_config=spec_config,
                    fn=_run_pass,
                )
            )

    arm_summaries = _summarize_interleaved_arms(
        arm_names,
        totals,
        cycles_by_arm,
        block_size,
    )
    return round_records, arm_summaries


def _execute_stage4_speedup(  # noqa: PLR0913 - remote GPU worker configuration surface
    *,
    finalists: list[dict[str, Any]],
    requires_custom_separate_stream_hook: bool,
    prompts_dir: str = DEFAULT_PROMPTS_DIR,
    checkpoints_dir: str = DEFAULT_CHECKPOINTS_DIR,
    run_id: str = "stage4_speedup_benchmark",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    block_size: int = DEFAULT_BLOCK_SIZE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    interleaved_rounds: int = STAGE4_INTERLEAVED_ROUNDS,
    min_prompts_per_bucket: int = STAGE4_MIN_PROMPTS_PER_BUCKET,
    buckets: list[str] | None = None,
    concurrencies: list[int] | None = None,
) -> dict[str, Any]:
    """GPU-only single-node 4xH200 Stage 4 interleaved speedup & 4-step attribution worker."""
    _validate_serialized_finalists(finalists)
    _require_positive_int(block_size, "block_size")
    _require_positive_int(max_new_tokens, "max_new_tokens")
    _require_positive_int(interleaved_rounds, "interleaved_rounds")
    _require_positive_int(min_prompts_per_bucket, "min_prompts_per_bucket")

    active_buckets = tuple(buckets) if buckets is not None else STAGE4_BENCHMARK_BUCKETS
    active_concurrencies = (
        tuple(concurrencies) if concurrencies is not None else STAGE4_CONCURRENCIES
    )
    if not active_buckets:
        message = "buckets must be non-empty."
        raise ValueError(message)
    if not active_concurrencies:
        message = "concurrencies must be non-empty."
        raise ValueError(message)

    started = time.monotonic()
    vllm = importlib.import_module("vllm")

    try:
        bucket_prompts = _load_bucket_prompts(
            Path(prompts_dir),
            active_buckets,
            min_prompts_per_bucket,
        )
        attribution_prompts = bucket_prompts[active_buckets[0]][: max(1, min_prompts_per_bucket)]
        attributed_arm = _select_attributed_arm(
            finalists,
            requires_custom_separate_stream_hook=requires_custom_separate_stream_hook,
        )
        capture_attribution = _measure_capture_attribution(
            vllm,
            model_path=model_path,
            attributed_arm=attributed_arm,
            checkpoints_dir=checkpoints_dir,
            sample_prompts=attribution_prompts,
            max_new_tokens=max_new_tokens,
            block_size=block_size,
        )
        engine_configs: list[tuple[str, dict[str, Any] | None]] = [
            ("target_only", None),
            *[
                (
                    str(arm["name"]),
                    {
                        "method": "dspark_glm53",
                        "model": f"{checkpoints_dir}/{arm['name']}",
                        "num_speculative_tokens": block_size,
                        "separate_stream_hook": _arm_requires_separate_stream_hook(arm),
                        "slots": arm["slots"],
                    },
                )
                for arm in finalists
            ],
        ]
        round_records, arm_summaries = _run_interleaved_rounds(
            vllm,
            model_path=model_path,
            engine_configs=engine_configs,
            bucket_prompts=bucket_prompts,
            concurrencies=active_concurrencies,
            interleaved_rounds=interleaved_rounds,
            max_new_tokens=max_new_tokens,
            block_size=block_size,
        )
    finally:
        _commit_volume(_EXPERIMENT_VOLUME)

    receipt = build_run_receipt(STAGE4_TOPOLOGY_KEY, run_id, time.monotonic() - started)
    return {
        "receipt": asdict(receipt),
        "stage": STAGE4_TOPOLOGY_KEY,
        "model_path": model_path,
        "use_forced_acceptance": False,
        "requires_custom_separate_stream_hook": requires_custom_separate_stream_hook,
        "attributed_arm": str(attributed_arm["name"]),
        "capture_attribution": capture_attribution,
        "interleaved_rounds": round_records,
        "arms": arm_summaries,
    }


def run_gate4a_rollback_qualification(  # noqa: PLR0913 - Modal CLI local entrypoint flags
    finalists: str = DEFAULT_FINALISTS_PATH,
    budget_file: str = DEFAULT_BUDGET_FILE,
    gates_file: str = DEFAULT_GATES_FILE,
    out: str | None = None,
    artifacts_dir: str = DEFAULT_ARTIFACTS_DIR,
    run_id: str = "gate4a_rollback",
    estimated_usd: float = DEFAULT_GATE4A_ESTIMATED_USD,
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    checkpoints_dir: str = DEFAULT_CHECKPOINTS_DIR,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> dict[str, Any]:
    """Local controller: validate finalists, run Gate 4a rollback on 4xH200, commit ledgers."""
    _require_positive_int(block_size, "block_size")
    finalist_sets = load_finalist_feature_sets(Path(finalists))
    plan = build_stage4_benchmark_plan(finalist_sets)
    gate_ledger = GateLedger(Path(gates_file))
    gate_ledger.assert_prerequisite_passed("gate_4a_vllm_rollback")

    ledger = BudgetLedger(Path(budget_file), experiment_id=DEFAULT_EXPERIMENT_ID)
    serialized_finalists = [serialize_feature_set(arm) for arm in plan.finalists]
    result_box: dict[str, dict[str, Any]] = {}

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        payload = _invoke_remote(
            _remote_gate4a_rollback,
            timeout_s,
            {
                "finalists": serialized_finalists,
                "requires_custom_separate_stream_hook": plan.requires_custom_separate_stream_hook,
                "run_id": dispatched_id,
                "model_path": model_path,
                "checkpoints_dir": checkpoints_dir,
                "block_size": block_size,
            },
        )
        result_box[dispatched_id] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(ledger, STAGE4_TOPOLOGY_KEY, [(run_id, estimated_usd)], _dispatch)
    result = dict(result_box[run_id])
    result["plan"] = _serialize_plan(plan)
    result["budget_summary"] = ledger.summary().to_dict()

    report_path = Path(out) if out is not None else Path(artifacts_dir) / "gate4a_rollback.json"
    _atomic_write_json(report_path, result)

    if not result.get("all_passed", False):
        failed = result.get("failed_cases", [])
        message = f"Gate 4a rollback qualification failed ({len(failed)} cases): {failed}."
        raise RuntimeError(message)

    gate_ledger.record_pass(
        "gate_4a_vllm_rollback",
        evidence=(
            f"passed={result['passed_cases']}/{result['total_cases']} "
            f"separate_stream_hook={plan.requires_custom_separate_stream_hook}"
        ),
    )
    return result


def run_stage4_speedup_benchmark(  # noqa: PLR0913 - Modal CLI local entrypoint flags
    finalists: str = DEFAULT_FINALISTS_PATH,
    budget_file: str = DEFAULT_BUDGET_FILE,
    gates_file: str = DEFAULT_GATES_FILE,
    out: str = DEFAULT_STAGE4_REPORT_PATH,
    prompts_dir: str = DEFAULT_PROMPTS_DIR,
    checkpoints_dir: str = DEFAULT_CHECKPOINTS_DIR,
    run_id: str = "stage4_speedup_benchmark",
    estimated_usd: float = DEFAULT_STAGE4_ESTIMATED_USD,
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    block_size: int = DEFAULT_BLOCK_SIZE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    interleaved_rounds: int = STAGE4_INTERLEAVED_ROUNDS,
    min_prompts_per_bucket: int = STAGE4_MIN_PROMPTS_PER_BUCKET,
) -> dict[str, Any]:
    """Local controller: validate plan, run Stage 4 speedup benchmark on 4xH200, commit ledgers."""
    _require_positive_int(block_size, "block_size")
    _require_positive_int(max_new_tokens, "max_new_tokens")
    _require_positive_int(interleaved_rounds, "interleaved_rounds")
    _require_positive_int(min_prompts_per_bucket, "min_prompts_per_bucket")

    finalist_sets = load_finalist_feature_sets(Path(finalists))
    base_plan = build_stage4_benchmark_plan(finalist_sets)
    plan = replace(
        base_plan,
        interleaved_rounds=interleaved_rounds,
        min_prompts_per_bucket=min_prompts_per_bucket,
    )
    if plan.use_forced_acceptance:
        message = "Stage 4 speedup benchmark must not enable forced acceptance."
        raise ValueError(message)

    gate_ledger = GateLedger(Path(gates_file))
    gate_ledger.assert_prerequisite_passed("gate_4b_speedup_benchmark")

    ledger = BudgetLedger(Path(budget_file), experiment_id=DEFAULT_EXPERIMENT_ID)
    serialized_finalists = [serialize_feature_set(arm) for arm in plan.finalists]
    result_box: dict[str, dict[str, Any]] = {}

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        payload = _invoke_remote(
            _remote_stage4_speedup,
            timeout_s,
            {
                "finalists": serialized_finalists,
                "requires_custom_separate_stream_hook": plan.requires_custom_separate_stream_hook,
                "prompts_dir": prompts_dir,
                "checkpoints_dir": checkpoints_dir,
                "run_id": dispatched_id,
                "model_path": model_path,
                "block_size": block_size,
                "max_new_tokens": max_new_tokens,
                "interleaved_rounds": interleaved_rounds,
                "min_prompts_per_bucket": min_prompts_per_bucket,
                "buckets": list(plan.buckets),
                "concurrencies": list(plan.concurrencies),
            },
        )
        result_box[dispatched_id] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(ledger, STAGE4_TOPOLOGY_KEY, [(run_id, estimated_usd)], _dispatch)
    result = dict(result_box[run_id])
    attribution = result.get("capture_attribution", {})
    missing_steps = [step for step in STAGE4_CAPTURE_ATTRIBUTION_STEPS if step not in attribution]
    if missing_steps:
        message = f"Stage 4 report missing capture attribution steps: {missing_steps}."
        raise RuntimeError(message)

    result["plan"] = _serialize_plan(plan)
    result["budget_summary"] = ledger.summary().to_dict()
    _atomic_write_json(Path(out), result)

    arms_summary = result.get("arms", {})
    evidence_parts = [
        f"{name}={metrics['speedup_vs_target_only']:.3f}x"
        for name, metrics in sorted(arms_summary.items())
    ]
    gate_ledger.record_pass(
        "gate_4b_speedup_benchmark",
        evidence=" ".join(evidence_parts) if evidence_parts else f"out={out}",
    )
    return result


_MODAL = _try_import_modal()
_EXPERIMENT_VOLUME: Any | None = None
app: Any | None = None
_remote_gate4a_rollback: Any
_remote_stage4_speedup: Any

if _MODAL is not None:
    app = _MODAL.App(APP_NAME)
    _IMAGE = build_modal_image()
    _EXPERIMENT_VOLUME = get_experiment_volume()
    _VOLUMES = {
        WEIGHTS_MOUNT_PATH: get_weights_volume(),
        EXPERIMENT_MOUNT_PATH: _EXPERIMENT_VOLUME,
    }
    _remote_gate4a_rollback = app.function(
        image=_IMAGE,
        gpu=modal_gpu_spec(STAGE4_TOPOLOGY_KEY),
        volumes=_VOLUMES,
        timeout=3600,
    )(_execute_gate4a_rollback)
    _remote_stage4_speedup = app.function(
        image=_IMAGE,
        gpu=modal_gpu_spec(STAGE4_TOPOLOGY_KEY),
        volumes=_VOLUMES,
        timeout=7200,
    )(_execute_stage4_speedup)
    run_gate4a_rollback_qualification = app.local_entrypoint(
        name="run_gate4a_rollback_qualification"
    )(run_gate4a_rollback_qualification)
    run_stage4_speedup_benchmark = app.local_entrypoint(name="run_stage4_speedup_benchmark")(
        run_stage4_speedup_benchmark
    )
else:
    _remote_gate4a_rollback = _execute_gate4a_rollback
    _remote_stage4_speedup = _execute_stage4_speedup


__all__ = [
    "APP_NAME",
    "DEFAULT_ARTIFACTS_DIR",
    "DEFAULT_BUDGET_FILE",
    "DEFAULT_CHECKPOINTS_DIR",
    "DEFAULT_FINALISTS_PATH",
    "DEFAULT_GATE4A_ESTIMATED_USD",
    "DEFAULT_GATE4A_REPORT_PATH",
    "DEFAULT_GATES_FILE",
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_PROMPTS_DIR",
    "DEFAULT_STAGE4_ESTIMATED_USD",
    "DEFAULT_STAGE4_REPORT_PATH",
    "STAGE4_TOPOLOGY_KEY",
    "app",
    "load_finalist_feature_sets",
    "run_gate4a_rollback_qualification",
    "run_stage4_speedup_benchmark",
    "serialize_feature_set",
]
