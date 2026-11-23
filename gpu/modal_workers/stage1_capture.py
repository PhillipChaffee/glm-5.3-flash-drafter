"""Modal Stage 1 GPU workers: Gate 0 parity, Stage 1a vLLM regen, and Stage 1b capture."""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from glm_flash_drafter.budget import (
    DEFAULT_EXPERIMENT_ID,
    MODAL_TOPOLOGIES,
    BudgetLedger,
    GateLedger,
)
from glm_flash_drafter.feature_cache import (
    ByteBudgetQueue,
    CacheManifestV3,
    FeatureCacheWriter,
)
from glm_flash_drafter.features import (
    HC_MULT,
    HIDDEN_SIZE,
    CapturePoolPlan,
    FeatureSlot,
    StreamMode,
    build_capture_pool_plan,
)
from glm_flash_drafter.regeneration import (
    GenerationRecipe,
    RegenerationJournal,
    TurnAttemptRecord,
    build_current_turn_loss_mask,
    strip_padding_by_length,
)
from glm_flash_drafter.target_adapter import (
    RawBlockCaptureSession,
    normalize_glm5_layer_types,
    verify_final_boundary_parity,
)
from gpu.modal_workers.common import (
    EXPERIMENT_MOUNT_PATH,
    WEIGHTS_MOUNT_PATH,
    RunReceipt,
    build_modal_image,
    build_run_receipt,
    get_experiment_volume,
    get_weights_volume,
    modal_gpu_spec,
)

if TYPE_CHECKING:
    import types
    from collections.abc import Iterator

APP_NAME = "glm53-layer-stream-exp1-stage1"
DEFAULT_MODEL_REVISION = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
DEFAULT_DATASET_REVISION = "openperfectblend-pinned"
DEFAULT_SHARD_MAX_BYTES = 1024 * 1024 * 1024
DEFAULT_QUEUE_MAX_BYTES = 2 * 1024 * 1024 * 1024
TIER_A_SMOKE_TOKENS = 100_000
TIER_A_FULL_TOKENS = 500_000
_BYTES_PER_GIB = 1024.0**3
_STREAM_MODES: tuple[StreamMode, ...] = ("stream_0", "stream_1", "stream_2", "stream_3")


def build_cache_manifest_from_plan(
    plan: CapturePoolPlan,
    target_revision: str = DEFAULT_MODEL_REVISION,
    metadata: dict[str, str] | None = None,
) -> CacheManifestV3:
    """Build a v3 feature cache manifest matching every boundary in ``plan``.

    Args:
        plan: Capture pool plan specifying full-stream and mean-only decoders.
        target_revision: Pinned target checkpoint revision string.
        metadata: Optional string provenance metadata stored in ``manifest.json``.

    Returns:
        Validated ``CacheManifestV3`` ready for ``FeatureCacheWriter``.
    """
    slots: list[FeatureSlot] = [
        FeatureSlot(decoder_index, stream_mode)
        for decoder_index in plan.full_stream_decoders
        for stream_mode in _STREAM_MODES[:HC_MULT]
    ]
    slots.extend(
        FeatureSlot(decoder_index, "raw_mean") for decoder_index in plan.mean_only_decoders
    )
    return CacheManifestV3(
        version=3,
        target_revision=target_revision,
        slots=tuple(slots),
        teacher_slot_id=f"M{plan.teacher_decoder + 1}",
        hidden_size=HIDDEN_SIZE,
        dtype="bfloat16",
        metadata=dict(metadata) if metadata is not None else {},
    )


def _try_import_modal() -> types.ModuleType | None:
    try:
        return importlib.import_module("modal")
    except ImportError:
        return None


def _verify_linear_attention_kernels() -> None:
    """Verify that ``fla`` and ``causal_conv1d`` are installed on the GPU worker."""
    for module_name in ("fla", "causal_conv1d"):
        try:
            importlib.import_module(module_name)
        except ImportError as exc:
            message = f"Required GLM-5.3-Flash linear-attention package missing: {module_name}."
            raise RuntimeError(message) from exc


def _load_target_model(model_path: str) -> tuple[Any, Any]:
    """Load GLM-5.3-Flash with normalized DSA layer types in bfloat16."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    config = transformers.AutoConfig.from_pretrained(model_path, trust_remote_code=False)
    text_config = getattr(config, "text_config", config)
    if hasattr(text_config, "layer_types") and text_config.layer_types is not None:
        text_config.layer_types = normalize_glm5_layer_types(text_config.layer_types)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path,
        config=config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    return model, tokenizer


def _tensor_to_bf16_bytes(tensor: object) -> bytes:
    """Serialize a ``(1, T, H)`` or ``(T, H)`` tensor into raw little-endian bfloat16 bytes."""
    torch = importlib.import_module("torch")
    raw_tensor = cast("Any", tensor)
    squeezed = raw_tensor.squeeze(0) if len(raw_tensor.shape) == 3 else raw_tensor  # noqa: PLR2004
    cpu_bf16 = squeezed.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    return bytes(cpu_bf16.view(torch.uint16).numpy().tobytes())


def _extract_slot_payloads(session: RawBlockCaptureSession) -> tuple[dict[str, bytes], bytes]:
    """Serialize captured full streams, mean streams, and teacher M45 into raw slot bytes."""
    payloads: dict[str, bytes] = {}
    for decoder_index, full_tensor in session.captured_full_streams.items():
        boundary_index = decoder_index + 1
        indexable = cast("Any", full_tensor)
        for stream_idx in range(HC_MULT):
            slot_id = f"B{boundary_index}.S{stream_idx}"
            payloads[slot_id] = _tensor_to_bf16_bytes(indexable[:, :, stream_idx, :])
    for decoder_index, mean_tensor in session.captured_mean_streams.items():
        payloads[f"M{decoder_index + 1}"] = _tensor_to_bf16_bytes(mean_tensor)
    if session.teacher_m45 is None:
        message = "RawBlockCaptureSession did not capture teacher M45."
        raise RuntimeError(message)
    return payloads, _tensor_to_bf16_bytes(session.teacher_m45)


def _directory_size_gib(path: Path) -> float:
    """Return total file size under ``path`` in GiB."""
    if not path.exists():
        return 0.0
    total_bytes = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    return total_bytes / _BYTES_PER_GIB


def _record_receipt_if_configured(
    budget_path: str | None,
    stage: str,
    receipt: RunReceipt,
    *,
    estimated_usd: float | None = None,
) -> None:
    """Commit ``receipt`` to ``BudgetLedger`` when a ledger path is supplied."""
    if budget_path is None:
        return
    ledger = BudgetLedger(Path(budget_path), experiment_id=DEFAULT_EXPERIMENT_ID)
    if estimated_usd is not None:
        ledger.reserve_run(
            receipt.run_id,
            stage,
            estimated_usd,
            experiment_id=DEFAULT_EXPERIMENT_ID,
        )
    ledger.record_actual(
        receipt.run_id,
        receipt.elapsed_seconds,
        receipt.gpu_usd,
        receipt.cpu_ram_usd,
        receipt.incremental_volume_gib,
        experiment_id=DEFAULT_EXPERIMENT_ID,
    )


def _commit_volume(volume: object | None) -> None:
    commit = getattr(volume, "commit", None)
    if callable(commit):
        commit()


def _execute_gate0_parity(  # noqa: PLR0913 - CLI and Modal worker configuration surface
    *,
    run_id: str = "gate0_parity",
    model_path: str = WEIGHTS_MOUNT_PATH,
    stage: str = "stage_1a",
    budget_path: str | None = None,
    gates_path: str | None = None,
    estimated_usd: float | None = None,
) -> RunReceipt:
    """Run Gate 0 stack parity check against GLM-5.3-Flash raw B45 and final RMSNorm."""
    started = time.monotonic()
    _verify_linear_attention_kernels()
    torch = importlib.import_module("torch")
    model, tokenizer = _load_target_model(model_path)
    language_model = model.model.language_model
    plan = build_capture_pool_plan()

    encoded = tokenizer("Gate 0 raw B45 parity check.", return_tensors="pt")
    input_ids = encoded["input_ids"].to(model.device)
    with torch.no_grad(), RawBlockCaptureSession(language_model, plan) as session:
        outputs = language_model(input_ids=input_ids, use_cache=False)
        raw_b45 = session.captured_full_streams[plan.teacher_decoder]

    report = verify_final_boundary_parity(
        raw_b45,
        outputs.last_hidden_state,
        language_model.norm,
        atol=0.0,
    )
    if not report.matched:
        message = (
            f"Gate 0 parity failed: max_abs_diff={report.max_abs_diff}, dtype={report.dtype_name}."
        )
        raise RuntimeError(message)

    receipt = build_run_receipt(stage, run_id, time.monotonic() - started)
    _record_receipt_if_configured(budget_path, stage, receipt, estimated_usd=estimated_usd)
    if gates_path is not None:
        GateLedger(Path(gates_path)).record_pass(
            "gate_0_stack_parity",
            evidence=f"max_abs_diff={report.max_abs_diff} dtype={report.dtype_name}",
        )
    _commit_volume(_EXPERIMENT_VOLUME)
    return receipt


def _iter_prompt_records(prompts_path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON prompt records from a JSONL file."""
    with prompts_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                yield json.loads(line)


def _execute_stage1a_regen(  # noqa: PLR0913 - CLI and Modal worker configuration surface
    *,
    prompts_jsonl_path: str,
    journal_path: str,
    run_id: str = "stage1a_regen",
    model_path: str = WEIGHTS_MOUNT_PATH,
    dataset_revision: str = DEFAULT_DATASET_REVISION,
    max_accounted_output_tokens: int = 500_000,
    budget_path: str | None = None,
    estimated_usd: float | None = None,
) -> RunReceipt:
    """Run sequential vLLM turn regeneration and journal exact engine token IDs."""
    started = time.monotonic()
    recipe = GenerationRecipe(
        dataset_revision=dataset_revision,
        temperature=1.0,
        top_p=0.95,
        reasoning_effort="max",
        clear_thinking=False,
        max_accounted_output_tokens=max_accounted_output_tokens,
    )
    journal_file = Path(journal_path)
    before_gib = _directory_size_gib(journal_file.parent)
    journal = RegenerationJournal(journal_file, recipe)

    vllm = importlib.import_module("vllm")
    llm = vllm.LLM(
        model=model_path,
        tensor_parallel_size=MODAL_TOPOLOGIES["stage_1a"].gpu_count,
        dtype="bfloat16",
    )
    sampling_params = vllm.SamplingParams(
        temperature=recipe.temperature,
        top_p=recipe.top_p,
        max_tokens=recipe.max_output_tokens,
    )

    for entry in _iter_prompt_records(Path(prompts_jsonl_path)):
        turn_id = str(entry["turn_id"])
        if turn_id in journal.accepted_turn_ids():
            continue
        if journal.remaining_output_budget() <= 0:
            break
        attempt_index = journal.reserve_attempt(turn_id)
        prompt_token_ids = [int(tok) for tok in entry["prompt_token_ids"]]
        outputs = llm.generate(
            prompts=[{"prompt_token_ids": prompt_token_ids}],
            sampling_params=sampling_params,
        )
        completion = outputs[0].outputs[0]
        raw_prompt = strip_padding_by_length(outputs[0].prompt_token_ids, len(prompt_token_ids))
        raw_completion = strip_padding_by_length(
            completion.token_ids,
            len(completion.token_ids),
        )
        record = TurnAttemptRecord(
            turn_id=turn_id,
            attempt_index=attempt_index,
            prompt_token_ids=raw_prompt,
            completion_token_ids=raw_completion,
            prompt_len=len(raw_prompt),
            completion_len=len(raw_completion),
            finish_reason=str(completion.finish_reason),
            stop_token_id=int(completion.stop_reason)
            if isinstance(completion.stop_reason, int)
            else None,
            accounted_output_tokens=len(raw_completion),
        )
        journal.commit_attempt(record)

    after_gib = _directory_size_gib(journal_file.parent)
    receipt = build_run_receipt(
        "stage_1a",
        run_id,
        time.monotonic() - started,
        incremental_volume_gib=max(0.0, after_gib - before_gib),
    )
    _record_receipt_if_configured(budget_path, "stage_1a", receipt, estimated_usd=estimated_usd)
    _commit_volume(_EXPERIMENT_VOLUME)
    return receipt


def _iter_accepted_journal_records(journal_path: Path) -> Iterator[TurnAttemptRecord]:
    """Yield accepted ``TurnAttemptRecord`` entries from a regeneration journal."""
    with journal_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            record = TurnAttemptRecord.from_dict(json.loads(line))
            if record.finish_reason == "stop":
                yield record


def _flush_sample_with_backpressure(
    queue: ByteBudgetQueue,
    writer: FeatureCacheWriter,
    record: TurnAttemptRecord,
    slot_payloads: dict[str, bytes],
    teacher_bytes: bytes,
) -> None:
    """Enforce ``ByteBudgetQueue`` backpressure before flushing one sample to ``writer``."""
    sequence_ids = (*record.prompt_token_ids, *record.completion_token_ids)
    attention_mask = (1,) * len(sequence_ids)
    loss_mask = build_current_turn_loss_mask(record.prompt_len, record.completion_len)
    queued_blob = b"".join((*slot_payloads.values(), teacher_bytes))
    pushed = queue.try_push(queued_blob)
    while not pushed and queue.queued_bytes > 0:
        queue.pop()
        pushed = queue.try_push(queued_blob)
    writer.write_sample(
        record_id=record.turn_id,
        family=record.turn_id.split(":", maxsplit=1)[0],
        split="train",
        token_ids=sequence_ids,
        attention_mask=attention_mask,
        loss_mask=loss_mask,
        slot_payloads=slot_payloads,
        teacher_bytes=teacher_bytes,
    )
    if pushed:
        queue.pop()


def _execute_stage1b_capture(  # noqa: PLR0913 - CLI and Modal worker configuration surface
    *,
    journal_path: str,
    cache_dir: str,
    tier: str = "a",
    smoke: bool = False,
    candidate_c: bool = False,
    run_id: str = "stage1b_capture",
    model_path: str = WEIGHTS_MOUNT_PATH,
    target_revision: str = DEFAULT_MODEL_REVISION,
    max_shard_bytes: int = DEFAULT_SHARD_MAX_BYTES,
    queue_max_bytes: int = DEFAULT_QUEUE_MAX_BYTES,
    budget_path: str | None = None,
    gates_path: str | None = None,
    estimated_usd: float | None = None,
) -> RunReceipt:
    """Capture Tier A or Tier B raw decoder hidden states into a v3 sharded feature cache."""
    if tier not in {"a", "b"}:
        message = f"tier must be 'a' or 'b', got {tier!r}."
        raise ValueError(message)

    started = time.monotonic()
    _verify_linear_attention_kernels()
    torch = importlib.import_module("torch")
    model, _tokenizer = _load_target_model(model_path)
    language_model = model.model.language_model

    plan = build_capture_pool_plan(full_stream_control=candidate_c)
    manifest = build_cache_manifest_from_plan(
        plan,
        target_revision=target_revision,
        metadata={
            "tier": tier,
            "smoke": str(smoke).lower(),
            "candidate_c": str(candidate_c).lower(),
        },
    )
    cache_root = Path(cache_dir)
    before_gib = _directory_size_gib(cache_root)
    queue = ByteBudgetQueue(max_bytes=queue_max_bytes)
    writer = FeatureCacheWriter(cache_root, manifest, max_shard_bytes=max_shard_bytes)

    token_limit = (
        TIER_A_SMOKE_TOKENS if (tier == "a" and smoke) else TIER_A_FULL_TOKENS if tier == "a" else 0
    )
    captured_tokens = 0
    try:
        for record in _iter_accepted_journal_records(Path(journal_path)):
            seq_ids = (*record.prompt_token_ids, *record.completion_token_ids)
            input_ids = torch.tensor([seq_ids], dtype=torch.long, device=model.device)
            with torch.no_grad(), RawBlockCaptureSession(language_model, plan) as session:
                language_model(input_ids=input_ids, use_cache=False)
                slot_payloads, teacher_bytes = _extract_slot_payloads(session)
            _flush_sample_with_backpressure(queue, writer, record, slot_payloads, teacher_bytes)
            captured_tokens += len(seq_ids)
            if token_limit > 0 and captured_tokens >= token_limit:
                break
    finally:
        writer.close()

    after_gib = _directory_size_gib(cache_root)
    receipt = build_run_receipt(
        "stage_1b",
        run_id,
        time.monotonic() - started,
        incremental_volume_gib=max(0.0, after_gib - before_gib),
    )
    _record_receipt_if_configured(budget_path, "stage_1b", receipt, estimated_usd=estimated_usd)
    if gates_path is not None and tier == "a" and smoke:
        GateLedger(Path(gates_path)).record_pass(
            "gate_1_100k_smoke",
            evidence=f"captured_tokens={captured_tokens} cache_dir={cache_dir}",
        )
    _commit_volume(_EXPERIMENT_VOLUME)
    return receipt


_MODAL = _try_import_modal()
_EXPERIMENT_VOLUME: Any | None = None
app: Any | None = None
run_gate0_parity: Any
run_stage1a_regen: Any
run_stage1b_capture: Any

if _MODAL is not None:
    app = _MODAL.App(APP_NAME)
    _IMAGE = build_modal_image()
    _EXPERIMENT_VOLUME = get_experiment_volume()
    _VOLUMES = {
        WEIGHTS_MOUNT_PATH: get_weights_volume(),
        EXPERIMENT_MOUNT_PATH: _EXPERIMENT_VOLUME,
    }
    run_gate0_parity = app.function(
        image=_IMAGE,
        gpu=modal_gpu_spec("stage_1a"),
        volumes=_VOLUMES,
        timeout=3600,
    )(_execute_gate0_parity)
    run_stage1a_regen = app.function(
        image=_IMAGE,
        gpu=modal_gpu_spec("stage_1a"),
        volumes=_VOLUMES,
        timeout=7200,
    )(_execute_stage1a_regen)
    run_stage1b_capture = app.function(
        image=_IMAGE,
        gpu=modal_gpu_spec("stage_1b"),
        volumes=_VOLUMES,
        timeout=7200,
    )(_execute_stage1b_capture)
else:
    run_gate0_parity = _execute_gate0_parity
    run_stage1a_regen = _execute_stage1a_regen
    run_stage1b_capture = _execute_stage1b_capture


__all__ = [
    "APP_NAME",
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_MODEL_REVISION",
    "DEFAULT_QUEUE_MAX_BYTES",
    "DEFAULT_SHARD_MAX_BYTES",
    "TIER_A_FULL_TOKENS",
    "TIER_A_SMOKE_TOKENS",
    "app",
    "build_cache_manifest_from_plan",
    "run_gate0_parity",
    "run_stage1a_regen",
    "run_stage1b_capture",
]
