"""Modal Stage 1 GPU workers and local-controller entrypoints."""

from __future__ import annotations

import importlib
import json
import os
import tempfile
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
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
    CANONICAL_ARMS,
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
    assign_prompt_family_splits,
    build_current_turn_loss_mask,
    strip_padding_by_length,
)
from glm_flash_drafter.target_adapter import (
    RawBlockCaptureSession,
    normalize_glm5_layer_types,
    verify_final_boundary_parity,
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
    from collections.abc import Callable, Iterator

APP_NAME = "glm53-layer-stream-exp1-stage1"
DEFAULT_MODEL_REVISION = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
DEFAULT_DATASET_REVISION = "openperfectblend-pinned"
DEFAULT_SHARD_MAX_BYTES = 1024 * 1024 * 1024
DEFAULT_QUEUE_MAX_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_COMMIT_INTERVAL = 10
DEFAULT_ARTIFACTS_DIR = "artifacts/runs"
TIER_A_SMOKE_TOKENS = 100_000
TIER_A_FULL_TOKENS = 500_000
_BYTES_PER_GIB = 1024.0**3
_STREAM_MODES: tuple[StreamMode, ...] = ("stream_0", "stream_1", "stream_2", "stream_3")
_VALID_STREAM_MODES: dict[str, StreamMode] = {
    "raw_mean": "raw_mean",
    "stream_0": "stream_0",
    "stream_1": "stream_1",
    "stream_2": "stream_2",
    "stream_3": "stream_3",
    "concat4": "concat4",
}


def load_candidate_c_slots(candidate_c_path: Path) -> tuple[FeatureSlot, ...]:
    """Load Candidate C's selected feature slots from a JSON file.

    Accepts either a JSON object with a ``"slots"`` list or a bare JSON list of
    slot dictionaries (``decoder_index``, ``stream_mode``, optional ``normalization``).

    Args:
        candidate_c_path: Path to the Candidate C JSON manifest.

    Returns:
        Tuple of validated ``FeatureSlot`` entries.
    """
    raw = json.loads(candidate_c_path.read_text(encoding="utf-8"))
    entries = raw["slots"] if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        message = f"Expected non-empty slot list in {candidate_c_path}."
        raise ValueError(message)
    slots: list[FeatureSlot] = []
    for entry in entries:
        mode_key = str(entry["stream_mode"])
        if mode_key not in _VALID_STREAM_MODES:
            message = f"Unsupported stream_mode {mode_key!r} in {candidate_c_path}."
            raise ValueError(message)
        slots.append(
            FeatureSlot(
                decoder_index=int(entry["decoder_index"]),
                stream_mode=_VALID_STREAM_MODES[mode_key],
                normalization=str(entry.get("normalization", "none")),
            )
        )
    return tuple(slots)


def build_tier_b_capture_pool_plan(candidate_c_path: Path | None = None) -> CapturePoolPlan:
    """Build the compact Tier B shortlist union across canonical arms and Candidate C.

    Preserves full 4-stream capture only for decoders requiring individual streams
    (such as Arm D's B45 and B30, plus any stream-specific Candidate C slots) and
    stores all remaining required decoders as mean-only (`M_k`).

    Args:
        candidate_c_path: Optional JSON file describing Candidate C's selected slots.

    Returns:
        Compact ``CapturePoolPlan`` for Tier B capture.
    """
    all_slots: list[FeatureSlot] = [slot for arm in CANONICAL_ARMS.values() for slot in arm.slots]
    if candidate_c_path is not None:
        all_slots.extend(load_candidate_c_slots(candidate_c_path))

    full_stream_set: set[int] = set()
    mean_only_set: set[int] = set()
    for slot in all_slots:
        if slot.stream_mode == "raw_mean":
            mean_only_set.add(slot.decoder_index)
        else:
            full_stream_set.add(slot.decoder_index)
    mean_only_set -= full_stream_set
    return CapturePoolPlan(
        full_stream_decoders=tuple(sorted(full_stream_set)),
        mean_only_decoders=tuple(sorted(mean_only_set)),
    )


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
    """Load GLM-5.3-Flash via Glm5NextForConditionalGeneration with native mixed-FP8 dtype."""
    transformers = importlib.import_module("transformers")
    config = transformers.AutoConfig.from_pretrained(model_path, trust_remote_code=False)
    text_config = getattr(config, "text_config", config)
    if hasattr(text_config, "layer_types") and text_config.layer_types is not None:
        text_config.layer_types = normalize_glm5_layer_types(text_config.layer_types)
    model_cls = getattr(transformers, "Glm5NextForConditionalGeneration", None)
    if model_cls is None:
        model_cls = transformers.AutoModelForImageTextToText
    model = model_cls.from_pretrained(
        model_path,
        config=config,
        dtype="auto",
        device_map="auto",
    )
    model.eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    return model, tokenizer


def _resolve_input_device(language_model: object, model: object) -> object:
    """Resolve input embedding device for multi-GPU ``device_map='auto'`` sharding."""
    embed_tokens = getattr(language_model, "embed_tokens", None)
    weight = getattr(embed_tokens, "weight", None)
    if weight is not None and hasattr(weight, "device"):
        return cast("object", weight.device)
    return cast("object", getattr(model, "device", "cpu"))


def _resolve_norm_device(norm_module: object) -> object | None:
    """Resolve final RMSNorm device when exposed via ``norm_module.weight``."""
    weight = getattr(norm_module, "weight", None)
    if weight is not None and hasattr(weight, "device"):
        return cast("object", weight.device)
    return None


def _align_tensor_device[T](tensor: T, device: object | None) -> T:
    """Move ``tensor`` onto ``device`` when it supports ``.to(...)``."""
    if device is None:
        return tensor
    to_method = getattr(tensor, "to", None)
    if callable(to_method):
        return cast("T", to_method(device))
    return tensor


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


def _commit_volume(volume: object | None) -> None:
    commit = getattr(volume, "commit", None)
    if callable(commit):
        commit()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist local run metrics JSON."""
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


@dataclass(frozen=True)
class _QueuedSample:
    record_id: str
    family: str
    split: str
    token_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    loss_mask: tuple[int, ...]
    slot_payloads: dict[str, bytes]
    teacher_bytes: bytes
    queue_chunks: int
    is_oversized: bool = False


class _AsyncCacheWriter:
    """Bounded producer/consumer writer using ``ByteBudgetQueue`` without copying payload bytes."""

    def __init__(self, writer: FeatureCacheWriter, max_bytes: int) -> None:
        self._writer = writer
        self._max_bytes = max_bytes
        self._byte_queue = ByteBudgetQueue(max_bytes=max_bytes)
        self._pending: deque[_QueuedSample] = deque()
        self._in_flight_count = 0
        self._oversized_in_flight = False
        self._condition = threading.Condition()
        self._closed = False
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _next_sample(self) -> _QueuedSample | None:
        with self._condition:
            while not self._pending and not self._closed:
                self._condition.wait()
            if not self._pending and self._closed:
                return None
            return self._pending.popleft()

    def _record_failure(self, sample: _QueuedSample, exc: BaseException) -> None:
        with self._condition:
            self._in_flight_count -= 1
            if sample.is_oversized:
                self._oversized_in_flight = False
            self._error = exc
            self._condition.notify_all()

    def _complete_sample(self, sample: _QueuedSample) -> None:
        with self._condition:
            for _ in range(sample.queue_chunks):
                self._byte_queue.pop()
            self._in_flight_count -= 1
            if sample.is_oversized:
                self._oversized_in_flight = False
            self._condition.notify_all()

    def _run(self) -> None:
        while (sample := self._next_sample()) is not None:
            try:
                self._writer.write_sample(
                    record_id=sample.record_id,
                    family=sample.family,
                    split=sample.split,
                    token_ids=sample.token_ids,
                    attention_mask=sample.attention_mask,
                    loss_mask=sample.loss_mask,
                    slot_payloads=sample.slot_payloads,
                    teacher_bytes=sample.teacher_bytes,
                )
            except BaseException as exc:  # noqa: BLE001 - propagate worker failure to producer
                self._record_failure(sample, exc)
                return
            self._complete_sample(sample)

    def _should_wait(self, sample_bytes: int, *, is_oversized: bool) -> bool:
        if self._error is not None:
            return False
        if is_oversized:
            return self._in_flight_count > 0
        if self._oversized_in_flight:
            return True
        return (
            self._byte_queue.queued_bytes > 0
            and self._byte_queue.queued_bytes + sample_bytes > self._max_bytes
        )

    def enqueue(
        self,
        record: TurnAttemptRecord,
        split: str,
        slot_payloads: dict[str, bytes],
        teacher_bytes: bytes,
    ) -> None:
        """Enqueue one sample under ``ByteBudgetQueue`` backpressure without byte concatenation."""
        chunks = [*slot_payloads.values(), teacher_bytes]
        sample_bytes = sum(len(chunk) for chunk in chunks)
        is_oversized = sample_bytes > self._max_bytes
        sequence_ids = (*record.prompt_token_ids, *record.completion_token_ids)
        with self._condition:
            while self._should_wait(sample_bytes, is_oversized=is_oversized):
                self._condition.wait()
            if self._error is not None:
                raise self._error
            pushed_chunks = 0
            if not is_oversized:
                for chunk in chunks:
                    self._byte_queue.try_push(chunk)
                    pushed_chunks += 1
            self._in_flight_count += 1
            if is_oversized:
                self._oversized_in_flight = True
            self._pending.append(
                _QueuedSample(
                    record_id=record.turn_id,
                    family=record.turn_id.split(":", maxsplit=1)[0],
                    split=split,
                    token_ids=sequence_ids,
                    attention_mask=(1,) * len(sequence_ids),
                    loss_mask=build_current_turn_loss_mask(
                        record.prompt_len,
                        record.completion_len,
                    ),
                    slot_payloads=slot_payloads,
                    teacher_bytes=teacher_bytes,
                    queue_chunks=pushed_chunks,
                    is_oversized=is_oversized,
                )
            )
            self._condition.notify_all()

    def close(self) -> None:
        """Drain queued writes, join the writer thread, and close ``FeatureCacheWriter``."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._thread.join()
        self._writer.close()
        if self._error is not None:
            raise self._error


def _execute_gate0_parity(
    *,
    run_id: str = "gate0_parity",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    stage: str = "stage_1a",
) -> dict[str, Any]:
    """GPU-only Gate 0 parity worker returning receipt and parity metrics."""
    started = time.monotonic()
    _verify_linear_attention_kernels()
    torch = importlib.import_module("torch")
    model, tokenizer = _load_target_model(model_path)
    language_model = model.model.language_model
    plan = build_capture_pool_plan()

    input_device = _resolve_input_device(language_model, model)
    encoded = tokenizer("Gate 0 raw B45 parity check.", return_tensors="pt")
    input_ids = _align_tensor_device(encoded["input_ids"], input_device)
    with torch.no_grad(), RawBlockCaptureSession(language_model, plan) as session:
        outputs = language_model(input_ids=input_ids, use_cache=False)
        raw_b45 = session.captured_full_streams[plan.teacher_decoder]

    norm_device = _resolve_norm_device(language_model.norm)
    aligned_raw_b45 = _align_tensor_device(cast("Any", raw_b45), norm_device)
    aligned_last_hidden = _align_tensor_device(outputs.last_hidden_state, norm_device)
    report = verify_final_boundary_parity(
        aligned_raw_b45,
        aligned_last_hidden,
        language_model.norm,
        atol=0.0,
    )
    if not report.matched:
        message = (
            f"Gate 0 parity failed: max_abs_diff={report.max_abs_diff}, dtype={report.dtype_name}."
        )
        raise RuntimeError(message)

    receipt = build_run_receipt(stage, run_id, time.monotonic() - started)
    _commit_volume(_EXPERIMENT_VOLUME)
    return {
        "receipt": asdict(receipt),
        "parity": {
            "matched": report.matched,
            "max_abs_diff": report.max_abs_diff,
            "dtype_name": report.dtype_name,
        },
        "model_path": model_path,
        "stage": stage,
    }


def _iter_prompt_records(prompts_path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON prompt records from a JSONL file."""
    with prompts_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                yield json.loads(line)


def _reserve_next_attempt(journal: RegenerationJournal, turn_id: str) -> tuple[str, int | None]:
    """Reserve a regeneration attempt, classifying cap exhaustion vs per-turn retry limit."""
    try:
        return "ok", journal.reserve_attempt(turn_id)
    except ValueError as exc:
        message = str(exc)
        if (
            "Total attempt limit reached" in message
            or "Accounted output budget exhausted" in message
        ):
            return "stop", None
        if "Per-turn retry limit reached" in message:
            return "skip", None
        raise


def _flush_regen_batch(
    llm: object,
    sampling_params: object,
    pending_batch: list[tuple[str, int, list[int]]],
    journal: RegenerationJournal,
) -> int:
    if not pending_batch:
        return 0
    outputs = cast("Any", llm).generate(
        prompts=[{"prompt_token_ids": p_ids} for _, _, p_ids in pending_batch],
        sampling_params=sampling_params,
    )
    committed = 0
    for (b_turn_id, b_attempt, b_prompt_ids), out in zip(
        pending_batch,
        outputs,
        strict=True,
    ):
        completion = out.outputs[0]
        raw_prompt = strip_padding_by_length(out.prompt_token_ids, len(b_prompt_ids))
        raw_completion = strip_padding_by_length(
            completion.token_ids,
            len(completion.token_ids),
        )
        record = TurnAttemptRecord(
            turn_id=b_turn_id,
            attempt_index=b_attempt,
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
        committed += 1
    pending_batch.clear()
    return committed


def _maybe_commit_regen_volume(flushed: int, committed_in_run: int, commit_interval: int) -> None:
    if flushed > 0 and commit_interval > 0 and committed_in_run % commit_interval == 0:
        _commit_volume(_EXPERIMENT_VOLUME)


def _next_regen_prompt_item(
    entry: dict[str, Any],
    journal: RegenerationJournal,
) -> tuple[str, tuple[str, int, list[int]] | None]:
    turn_id = str(entry["turn_id"])
    if turn_id in journal.accepted_turn_ids():
        return "skip", None
    status, attempt_index = _reserve_next_attempt(journal, turn_id)
    if status == "stop":
        return "stop", None
    if status == "skip" or attempt_index is None:
        return "skip", None
    prompt_token_ids = [int(tok) for tok in entry["prompt_token_ids"]]
    return "ok", (turn_id, attempt_index, prompt_token_ids)


def _execute_stage1a_regen(  # noqa: PLR0913 - remote GPU worker configuration surface
    *,
    prompts_jsonl_path: str,
    journal_path: str,
    run_id: str = "stage1a_regen",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    dataset_revision: str = DEFAULT_DATASET_REVISION,
    max_attempts: int = 50,
    max_output_tokens: int = 500_000,
    long_context_quota_pct: float = 0.0,
    commit_interval: int = DEFAULT_COMMIT_INTERVAL,
) -> dict[str, Any]:
    """GPU-only sequential vLLM regeneration worker with periodic and finally volume commits."""
    started = time.monotonic()
    recipe = GenerationRecipe(
        dataset_revision=dataset_revision,
        temperature=1.0,
        top_p=0.95,
        reasoning_effort="max",
        clear_thinking=False,
        max_attempts=max_attempts,
        max_accounted_output_tokens=max_output_tokens,
    )
    journal_file = Path(journal_path)
    before_gib = _directory_size_gib(journal_file.parent)
    journal = RegenerationJournal(journal_file, recipe)

    vllm = importlib.import_module("vllm")
    llm = vllm.LLM(
        model=model_path,
        tensor_parallel_size=MODAL_TOPOLOGIES["stage_1a"].gpu_count,
        dtype="auto",
        max_model_len=65_536,
    )
    sampling_params = vllm.SamplingParams(
        temperature=recipe.temperature,
        top_p=recipe.top_p,
        max_tokens=recipe.max_output_tokens,
        stop_token_ids=[154820, 154827, 154829],
    )

    committed_in_run = 0
    batch_size = 16
    pending_batch: list[tuple[str, int, list[int]]] = []

    try:
        for entry in _iter_prompt_records(Path(prompts_jsonl_path)):
            status, item = _next_regen_prompt_item(entry, journal)
            if status == "stop":
                break
            if item is None:
                continue
            pending_batch.append(item)
            if len(pending_batch) >= batch_size:
                flushed = _flush_regen_batch(llm, sampling_params, pending_batch, journal)
                committed_in_run += flushed
                _maybe_commit_regen_volume(flushed, committed_in_run, commit_interval)
                if journal.remaining_output_budget() <= 0:
                    break
        flushed = _flush_regen_batch(llm, sampling_params, pending_batch, journal)
        committed_in_run += flushed
        _maybe_commit_regen_volume(flushed, committed_in_run, commit_interval)
    finally:
        _commit_volume(_EXPERIMENT_VOLUME)

    after_gib = _directory_size_gib(journal_file.parent)
    receipt = build_run_receipt(
        "stage_1a",
        run_id,
        time.monotonic() - started,
        incremental_volume_gib=max(0.0, after_gib - before_gib),
    )
    return {
        "receipt": asdict(receipt),
        "committed_attempts": committed_in_run,
        "accepted_turns": len(journal.accepted_turn_ids()),
        "remaining_output_budget": journal.remaining_output_budget(),
        "long_context_quota_pct": long_context_quota_pct,
        "journal_path": journal_path,
    }


def _load_accepted_journal_records(journal_path: Path) -> list[TurnAttemptRecord]:
    """Load all accepted ``TurnAttemptRecord`` entries from a regeneration journal."""
    records: list[TurnAttemptRecord] = []
    with journal_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            record = TurnAttemptRecord.from_dict(json.loads(line))
            if record.finish_reason == "stop":
                records.append(record)
    return records


_EMPTY_CACHE_MIN_SEQ_LEN = 4096


def _maybe_empty_cuda_cache(torch_mod: object) -> None:
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is not None and callable(getattr(cuda_mod, "empty_cache", None)):
        cuda_mod.empty_cache()


def _capture_single_sample(
    torch_mod: object,
    language_model: object,
    plan: CapturePoolPlan,
    input_device: object,
    seq_ids: tuple[int, ...],
) -> tuple[dict[str, bytes], bytes] | None:
    """Run one forward pass with CPU hook offload, returning None on CUDA OOM."""
    torch_any = cast("Any", torch_mod)
    lm_any = cast("Any", language_model)
    input_ids = torch_any.tensor([seq_ids], dtype=torch_any.long, device=input_device)
    try:
        with (
            torch_any.no_grad(),
            RawBlockCaptureSession(lm_any, plan, offload_to_cpu=True) as session,
        ):
            lm_any(input_ids=input_ids, use_cache=False)
            return _extract_slot_payloads(session)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        _maybe_empty_cuda_cache(torch_mod)
        return None


def _resolve_stage1b_plan(tier: str, candidate_c: str | None) -> CapturePoolPlan:
    if tier == "a":
        return build_capture_pool_plan(full_stream_control=False)
    return build_tier_b_capture_pool_plan(Path(candidate_c) if candidate_c is not None else None)


def _resolve_stage1b_token_limit(
    tier: str,
    *,
    smoke: bool,
    target_positions: int | None,
) -> int:
    if target_positions is not None:
        return target_positions
    if tier == "a":
        return TIER_A_SMOKE_TOKENS if smoke else TIER_A_FULL_TOKENS
    return 0


def _execute_stage1b_capture(  # noqa: PLR0913 - remote GPU worker configuration surface
    *,
    journal_path: str,
    cache_dir: str,
    tier: str = "a",
    smoke: bool = False,
    target_positions: int | None = None,
    candidate_c: str | None = None,
    run_id: str = "stage1b_capture",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    target_revision: str = DEFAULT_MODEL_REVISION,
    max_shard_bytes: int = DEFAULT_SHARD_MAX_BYTES,
    queue_max_bytes: int = DEFAULT_QUEUE_MAX_BYTES,
    split_seed: int = 42,
) -> dict[str, Any]:
    """GPU-only Tier A/Tier B capture worker using prompt-family splits and async writer queue."""
    if tier not in {"a", "b"}:
        message = f"tier must be 'a' or 'b', got {tier!r}."
        raise ValueError(message)

    started = time.monotonic()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _verify_linear_attention_kernels()
    torch = importlib.import_module("torch")
    model, _tokenizer = _load_target_model(model_path)
    language_model = model.model.language_model
    input_device = _resolve_input_device(language_model, model)

    plan = _resolve_stage1b_plan(tier, candidate_c)
    manifest = build_cache_manifest_from_plan(
        plan,
        target_revision=target_revision,
        metadata={
            "tier": tier,
            "smoke": str(smoke).lower(),
            "candidate_c": candidate_c or "",
        },
    )
    records = _load_accepted_journal_records(Path(journal_path))
    family_splits = assign_prompt_family_splits(
        [record.turn_id.split(":", maxsplit=1)[0] for record in records],
        seed=split_seed,
    )

    cache_root = Path(cache_dir)
    before_gib = _directory_size_gib(cache_root)
    raw_writer = FeatureCacheWriter(cache_root, manifest, max_shard_bytes=max_shard_bytes)
    async_writer = _AsyncCacheWriter(raw_writer, max_bytes=queue_max_bytes)

    token_limit = _resolve_stage1b_token_limit(tier, smoke=smoke, target_positions=target_positions)
    captured_tokens = 0
    captured_samples = 0
    skipped_oom_samples = 0
    try:
        for record in records:
            seq_ids = (*record.prompt_token_ids, *record.completion_token_ids)
            captured = _capture_single_sample(torch, language_model, plan, input_device, seq_ids)
            if captured is None:
                skipped_oom_samples += 1
                continue
            slot_payloads, teacher_bytes = captured
            family = record.turn_id.split(":", maxsplit=1)[0]
            async_writer.enqueue(record, family_splits[family], slot_payloads, teacher_bytes)
            captured_tokens += len(seq_ids)
            captured_samples += 1
            if len(seq_ids) > _EMPTY_CACHE_MIN_SEQ_LEN:
                _maybe_empty_cuda_cache(torch)
            if token_limit > 0 and captured_tokens >= token_limit:
                break
    finally:
        async_writer.close()
        _commit_volume(_EXPERIMENT_VOLUME)

    after_gib = _directory_size_gib(cache_root)
    receipt = build_run_receipt(
        "stage_1b",
        run_id,
        time.monotonic() - started,
        incremental_volume_gib=max(0.0, after_gib - before_gib),
    )
    return {
        "receipt": asdict(receipt),
        "tier": tier,
        "smoke": smoke,
        "captured_samples": captured_samples,
        "captured_tokens": captured_tokens,
        "skipped_oom_samples": skipped_oom_samples,
        "total_vectors_per_token": plan.total_vectors_per_token,
        "cache_dir": cache_dir,
    }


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


def run_gate0_parity(  # noqa: PLR0913, PLR0917 - Modal CLI local entrypoint flags
    budget_file: str = "artifacts/budget.json",
    gates_file: str = "artifacts/gates.json",
    artifacts_dir: str = DEFAULT_ARTIFACTS_DIR,
    run_id: str = "gate0_parity",
    estimated_usd: float = 10.0,
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    stage: str = "stage_1a",
) -> dict[str, Any]:
    """Local controller: reserve budget, run remote Gate 0 parity, commit ledger & gate."""
    ledger = BudgetLedger(Path(budget_file), experiment_id=DEFAULT_EXPERIMENT_ID)
    result_box: dict[str, dict[str, Any]] = {}

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        payload = _invoke_remote(
            _remote_gate0_parity,
            timeout_s,
            {"run_id": dispatched_id, "model_path": model_path, "stage": stage},
        )
        result_box[dispatched_id] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(ledger, stage, [(run_id, estimated_usd)], _dispatch)
    result = result_box[run_id]
    _atomic_write_json(Path(artifacts_dir) / f"{run_id}.json", result)
    parity = result["parity"]
    GateLedger(Path(gates_file)).record_pass(
        "gate_0_stack_parity",
        evidence=f"max_abs_diff={parity['max_abs_diff']} dtype={parity['dtype_name']}",
    )
    return result


def run_stage1a_regen(  # noqa: PLR0913, PLR0917 - Modal CLI local entrypoint flags
    prompts_jsonl_path: str = f"{EXPERIMENT_MOUNT_PATH}/prompts/openperfectblend.jsonl",
    journal_path: str = f"{EXPERIMENT_MOUNT_PATH}/regen/journal.jsonl",
    budget_file: str = "artifacts/budget.json",
    artifacts_dir: str = DEFAULT_ARTIFACTS_DIR,
    run_id: str = "stage1a_regen",
    estimated_usd: float = 50.0,
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    dataset_revision: str = DEFAULT_DATASET_REVISION,
    max_attempts: int = 50,
    max_output_tokens: int = 500_000,
    long_context_quota_pct: float = 0.0,
) -> dict[str, Any]:
    """Local controller: reserve budget, run remote Stage 1a regen, commit ledger & metrics."""
    ledger = BudgetLedger(Path(budget_file), experiment_id=DEFAULT_EXPERIMENT_ID)
    result_box: dict[str, dict[str, Any]] = {}

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        payload = _invoke_remote(
            _remote_stage1a_regen,
            timeout_s,
            {
                "prompts_jsonl_path": prompts_jsonl_path,
                "journal_path": journal_path,
                "run_id": dispatched_id,
                "model_path": model_path,
                "dataset_revision": dataset_revision,
                "max_attempts": max_attempts,
                "max_output_tokens": max_output_tokens,
                "long_context_quota_pct": long_context_quota_pct,
            },
        )
        result_box[dispatched_id] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(ledger, "stage_1a", [(run_id, estimated_usd)], _dispatch)
    result = result_box[run_id]
    _atomic_write_json(Path(artifacts_dir) / f"{run_id}.json", result)
    return result


def run_stage1b_capture(  # noqa: PLR0913, PLR0917 - Modal CLI local entrypoint flags
    journal_path: str = f"{EXPERIMENT_MOUNT_PATH}/regen/journal.jsonl",
    cache_dir: str = f"{EXPERIMENT_MOUNT_PATH}/cache",
    tier: str = "a",
    smoke: bool = False,  # noqa: FBT001, FBT002 - Modal CLI flag
    target_positions: int | None = None,
    candidate_c: str | None = None,
    budget_file: str = "artifacts/budget.json",
    gates_file: str = "artifacts/gates.json",
    artifacts_dir: str = DEFAULT_ARTIFACTS_DIR,
    run_id: str = "stage1b_capture",
    estimated_usd: float = 40.0,
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    target_revision: str = DEFAULT_MODEL_REVISION,
) -> dict[str, Any]:
    """Local controller: reserve budget, run remote Stage 1b capture, commit ledger & gate."""
    ledger = BudgetLedger(Path(budget_file), experiment_id=DEFAULT_EXPERIMENT_ID)
    result_box: dict[str, dict[str, Any]] = {}

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        payload = _invoke_remote(
            _remote_stage1b_capture,
            timeout_s,
            {
                "journal_path": journal_path,
                "cache_dir": cache_dir,
                "tier": tier,
                "smoke": smoke,
                "target_positions": target_positions,
                "candidate_c": candidate_c,
                "run_id": dispatched_id,
                "model_path": model_path,
                "target_revision": target_revision,
            },
        )
        result_box[dispatched_id] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(ledger, "stage_1b", [(run_id, estimated_usd)], _dispatch)
    result = result_box[run_id]
    _atomic_write_json(Path(artifacts_dir) / f"{run_id}.json", result)
    if tier == "a" and smoke:
        GateLedger(Path(gates_file)).record_pass(
            "gate_1_100k_smoke",
            evidence=f"captured_tokens={result['captured_tokens']} cache_dir={cache_dir}",
        )
    return result


_MODAL = _try_import_modal()
_EXPERIMENT_VOLUME: Any | None = None
app: Any | None = None
_remote_gate0_parity: Any
_remote_stage1a_regen: Any
_remote_stage1b_capture: Any

if _MODAL is not None:
    app = _MODAL.App(APP_NAME)
    _IMAGE = build_modal_image()
    _EXPERIMENT_VOLUME = get_experiment_volume()
    _VOLUMES = {
        WEIGHTS_MOUNT_PATH: get_weights_volume(),
        EXPERIMENT_MOUNT_PATH: _EXPERIMENT_VOLUME,
    }
    _remote_gate0_parity = app.function(
        image=_IMAGE,
        gpu=modal_gpu_spec("stage_1a"),
        volumes=_VOLUMES,
        timeout=3600,
    )(_execute_gate0_parity)
    _remote_stage1a_regen = app.function(
        image=_IMAGE,
        gpu=modal_gpu_spec("stage_1a"),
        volumes=_VOLUMES,
        timeout=7200,
    )(_execute_stage1a_regen)
    _remote_stage1b_capture = app.function(
        image=_IMAGE,
        gpu=modal_gpu_spec("stage_1b"),
        volumes=_VOLUMES,
        timeout=7200,
    )(_execute_stage1b_capture)
    run_gate0_parity = app.local_entrypoint(name="run_gate0_parity")(run_gate0_parity)
    run_stage1a_regen = app.local_entrypoint(name="run_stage1a_regen")(run_stage1a_regen)
    run_stage1b_capture = app.local_entrypoint(name="run_stage1b_capture")(run_stage1b_capture)
else:
    _remote_gate0_parity = _execute_gate0_parity
    _remote_stage1a_regen = _execute_stage1a_regen
    _remote_stage1b_capture = _execute_stage1b_capture


__all__ = [
    "APP_NAME",
    "DEFAULT_ARTIFACTS_DIR",
    "DEFAULT_COMMIT_INTERVAL",
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_MODEL_REVISION",
    "DEFAULT_QUEUE_MAX_BYTES",
    "DEFAULT_SHARD_MAX_BYTES",
    "TIER_A_FULL_TOKENS",
    "TIER_A_SMOKE_TOKENS",
    "app",
    "build_cache_manifest_from_plan",
    "build_tier_b_capture_pool_plan",
    "load_candidate_c_slots",
    "run_gate0_parity",
    "run_stage1a_regen",
    "run_stage1b_capture",
]
