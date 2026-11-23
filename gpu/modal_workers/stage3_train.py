"""Modal Stage 3 parallel drafter training and offline held-out evaluation workers."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from glm_flash_drafter.budget import DEFAULT_EXPERIMENT_ID, BudgetLedger, GateLedger
from glm_flash_drafter.drafter import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_MASK_TOKEN_ID,
    GlmDrafterConfig,
    PreFcSlotNorm,
    build_document_window_mask,
    build_glm_dspark_drafter,
)
from glm_flash_drafter.feature_cache import CachedSampleView, FeatureCacheReader
from glm_flash_drafter.features import (
    CANONICAL_ARMS,
    HIDDEN_SIZE,
    FeatureSet,
    FeatureSlot,
    StreamMode,
    deduplicate_arms,
)
from glm_flash_drafter.objectives import CE_WEIGHT, CONF_WEIGHT, TV_WEIGHT, position_decay_weights
from glm_flash_drafter.offline_eval import (
    AnchorEvalRecord,
    ArmRankingRow,
    OfflineArmReport,
    rank_stage3_arms,
    summarize_offline_arm,
)
from glm_flash_drafter.target_adapter import load_frozen_target_tensors
from glm_flash_drafter.trainer import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHECKPOINT_EVERY_STEPS,
    DEFAULT_GRAD_ACCUM_STEPS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEED,
    DEFAULT_TOTAL_TOKENS,
    RESUME_METADATA_FILENAME,
    ExactResumeMetadata,
    TrainingRunConfig,
    accumulate_valid_count_loss,
    assert_matched_shared_init,
    derive_feature_block_seed,
    load_and_verify_resume_metadata,
    save_resume_metadata,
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
    from collections.abc import Callable, Mapping, Sequence

APP_NAME = "glm53-layer-stream-exp1-stage3"
DEFAULT_ARTIFACTS_DIR = "artifacts/runs"
DEFAULT_EVAL_OUT_DIR = "artifacts/runs/stage3_eval"
DEFAULT_TRAIN_ESTIMATED_USD = 40.0
DEFAULT_EVAL_ESTIMATED_USD = 8.0
CHECKPOINT_WEIGHTS_FILENAME = "checkpoint.pt"
RANKINGS_FILENAME = "stage3_arm_rankings.json"
FINALISTS_FILENAME = "top2_finalists.json"

_BYTES_PER_GIB = 1024.0**3
_FROZEN_KEY_MAP: dict[str, str] = {
    "model.language_model.embed_tokens.weight": "embed_tokens",
    "lm_head.weight": "lm_head",
    "model.language_model.norm.weight": "teacher_norm",
}
_VALID_STREAM_MODES: dict[str, StreamMode] = {
    "raw_mean": "raw_mean",
    "stream_0": "stream_0",
    "stream_1": "stream_1",
    "stream_2": "stream_2",
    "stream_3": "stream_3",
    "concat4": "concat4",
}
_VALID_PRE_FC_NORMS: dict[str, PreFcSlotNorm] = {"none": "none", "per_slot_rms": "per_slot_rms"}


@dataclass(frozen=True)
class _WorkerRuntime:
    torch_mod: types.ModuleType
    drafter: object
    device: str


@dataclass(frozen=True)
class _AnchorBlock:
    anchor_pos: int
    draft_token_ids: tuple[int, ...]
    target_token_ids: tuple[int, ...]
    prev_token_ids: tuple[int, ...]
    valid_mask: tuple[int, ...]
    full_eight_eligible: bool


@dataclass
class _TrainLoopState:
    step: int
    tokens_seen: int
    cursor_idx: int
    final_loss: float = 0.0


def serialize_feature_set(feature_set: FeatureSet) -> list[dict[str, Any]]:
    """Serialize a ``FeatureSet`` into JSON-safe slot dictionaries for remote workers."""
    return [
        {
            "decoder_index": slot.decoder_index,
            "stream_mode": slot.stream_mode,
            "normalization": slot.normalization,
        }
        for slot in feature_set.slots
    ]


def deserialize_feature_set(
    arm_name: str, serialized_slots: Sequence[Mapping[str, Any]]
) -> FeatureSet:
    """Reconstruct a validated ``FeatureSet`` from serialized slot dictionaries."""
    if not serialized_slots:
        message = f"Serialized slots for arm {arm_name!r} must be non-empty."
        raise ValueError(message)
    slots: list[FeatureSlot] = []
    for entry in serialized_slots:
        mode_key = str(entry["stream_mode"])
        if mode_key not in _VALID_STREAM_MODES:
            message = f"Unsupported stream_mode {mode_key!r} for arm {arm_name!r}."
            raise ValueError(message)
        slots.append(
            FeatureSlot(
                decoder_index=int(entry["decoder_index"]),
                stream_mode=_VALID_STREAM_MODES[mode_key],
                normalization=str(entry.get("normalization", "none")),
            )
        )
    return FeatureSet(name=arm_name, slots=tuple(slots))


def load_candidate_c_feature_set(candidate_c_path: Path) -> FeatureSet:
    """Load Candidate C's ``FeatureSet`` locally from a JSON manifest file."""
    raw = json.loads(candidate_c_path.read_text(encoding="utf-8"))
    arm_name = str(raw.get("name", "C")) if isinstance(raw, dict) else "C"
    entries = raw.get("slots") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        message = f"Expected non-empty slot list in {candidate_c_path}."
        raise ValueError(message)
    return deserialize_feature_set(arm_name, entries)


def resolve_stage3_arms(candidate_c_path: Path | None = None) -> tuple[FeatureSet, ...]:
    """Return the deduplicated Stage 3 arm suite including optional Candidate C."""
    arms: list[FeatureSet] = list(CANONICAL_ARMS.values())
    if candidate_c_path is not None:
        arms.append(load_candidate_c_feature_set(candidate_c_path))
    return deduplicate_arms(arms)


def _resolve_single_arm(arm_name: str, candidate_c: str | None) -> FeatureSet:
    if arm_name in CANONICAL_ARMS:
        return CANONICAL_ARMS[arm_name]
    if candidate_c is not None:
        candidate_fs = load_candidate_c_feature_set(Path(candidate_c))
        if candidate_fs.name == arm_name:
            return candidate_fs
    message = f"Unknown arm {arm_name!r}; expected one of {sorted(CANONICAL_ARMS)} or Candidate C."
    raise ValueError(message)


def _parse_pre_fc_norm(value: str) -> PreFcSlotNorm:
    if value not in _VALID_PRE_FC_NORMS:
        message = f"pre_fc_slot_norm must be one of {sorted(_VALID_PRE_FC_NORMS)}, got {value!r}."
        raise ValueError(message)
    return _VALID_PRE_FC_NORMS[value]


def _try_import_modal() -> types.ModuleType | None:
    try:
        return importlib.import_module("modal")
    except ImportError:
        return None


def _directory_size_gib(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) / _BYTES_PER_GIB


def _commit_volume(volume: object | None) -> None:
    commit = getattr(volume, "commit", None)
    if callable(commit):
        commit()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _invoke_remote(remote_handle: object, timeout_s: int, kwargs: dict[str, Any]) -> dict[str, Any]:
    with_options = getattr(remote_handle, "with_options", None)
    if callable(with_options):
        return cast("dict[str, Any]", with_options(timeout=timeout_s).remote(**kwargs))
    return cast("Callable[..., dict[str, Any]]", remote_handle)(**kwargs)


def _select_device(torch_mod: types.ModuleType) -> str:
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
        return "cuda"
    return "cpu"


def _load_drafter_frozen_tensors(model_path: str, *, device: str) -> dict[str, Any]:
    model_dir = Path(model_path)
    raw = load_frozen_target_tensors(
        model_dir, model_dir / "model.safetensors.index.json", framework="pt", device=device
    )
    return {short: raw[full] for full, short in _FROZEN_KEY_MAP.items()}


def _tensor_sha256(torch_mod: types.ModuleType, tensor: object) -> str:
    t_mod = cast("Any", torch_mod)
    detached = cast("Any", tensor).detach().to(device="cpu", dtype=t_mod.float32).contiguous()
    return hashlib.sha256(bytes(detached.numpy().tobytes())).hexdigest()


def _apply_matched_shared_init(
    runtime: _WorkerRuntime, feature_set: FeatureSet, base_seed: int
) -> tuple[dict[str, str], dict[str, str]]:
    t_mod, drafter = cast("Any", runtime.torch_mod), cast("Any", runtime.drafter)
    fc_weight, hidden = drafter.fc.weight, drafter.config.hidden_size
    fc_hashes: dict[str, str] = {}
    col = 0
    with t_mod.no_grad():
        for slot in feature_set.slots:
            cols = slot.width_units * hidden
            gen = t_mod.Generator(device="cpu")
            gen.manual_seed(derive_feature_block_seed(slot, base_seed=base_seed))
            block = t_mod.empty((hidden, cols), dtype=t_mod.float32)
            block.normal_(mean=0.0, std=0.02, generator=gen)
            col_slice = fc_weight[:, col : col + cols]
            col_slice.copy_(block.to(device=fc_weight.device, dtype=fc_weight.dtype))
            fc_hashes[slot.slot_id] = _tensor_sha256(runtime.torch_mod, col_slice)
            col += cols
    trunk_hashes = {
        name: _tensor_sha256(runtime.torch_mod, param)
        for name, param in drafter.named_parameters()
        if not name.startswith(("fc.", "pre_fc_norms."))
    }
    return trunk_hashes, fc_hashes


def _assert_teacher_norm_frozen(drafter: object) -> None:
    params = list(cast("Any", drafter).teacher_norm.parameters())
    if not params or any(bool(param.requires_grad) for param in params):
        message = "teacher_norm must remain frozen (requires_grad=False)."
        raise RuntimeError(message)


def _decode_sample_tensors(
    runtime: _WorkerRuntime, sample: CachedSampleView, width_units: int
) -> tuple[object, object]:
    t_mod, seq_len = cast("Any", runtime.torch_mod), len(sample.token_ids)
    feat_u16 = t_mod.frombuffer(bytearray(sample.feature_bytes), dtype=t_mod.uint16).clone()
    slot_major = feat_u16.view(t_mod.bfloat16).reshape((width_units, seq_len, HIDDEN_SIZE))
    ctx = slot_major.to(device=runtime.device).permute(1, 0, 2).reshape(1, seq_len, -1)
    t_u16 = t_mod.frombuffer(bytearray(sample.teacher_bytes), dtype=t_mod.uint16).clone()
    teacher = (
        t_u16.view(t_mod.bfloat16).reshape((1, seq_len, HIDDEN_SIZE)).to(device=runtime.device)
    )
    return cast("object", ctx), cast("object", teacher)


def _build_rng_state_hash(torch_mod: types.ModuleType, step: int, seed: int) -> str:
    get_rng = getattr(torch_mod, "get_rng_state", None)
    if callable(get_rng):
        return hashlib.sha256(bytes(cast("Any", get_rng()).numpy().tobytes())).hexdigest()
    return hashlib.sha256(f"{seed}:{step}".encode()).hexdigest()


def _extract_anchor_blocks(
    sample: CachedSampleView,
    block_size: int = DEFAULT_BLOCK_SIZE,
    mask_token_id: int = DEFAULT_MASK_TOKEN_ID,
) -> list[_AnchorBlock]:
    seq_len = len(sample.token_ids)
    blocks: list[_AnchorBlock] = []
    pos = 1
    while pos < seq_len:
        if not sample.loss_mask[pos]:
            pos += 1
            continue
        span = min(block_size, seq_len - pos)
        targets = list(sample.token_ids[pos : pos + span])
        valid = [int(sample.loss_mask[pos + j]) for j in range(span)]
        full_eight = span == block_size and all(valid)
        if span < block_size:
            pad = block_size - span
            targets.extend([mask_token_id] * pad)
            valid.extend([0] * pad)
        anchor = sample.token_ids[pos - 1]
        blocks.append(
            _AnchorBlock(
                anchor_pos=pos,
                draft_token_ids=(anchor, *([mask_token_id] * (block_size - 1))),
                target_token_ids=tuple(targets),
                prev_token_ids=(anchor, *targets[:-1]),
                valid_mask=tuple(valid),
                full_eight_eligible=full_eight,
            )
        )
        pos += block_size
    return blocks


def _forward_block_logits(
    runtime: _WorkerRuntime,
    context_features: object,
    teacher_m45: object,
    block: _AnchorBlock,
) -> tuple[object, object, object]:
    t_mod, drafter = cast("Any", runtime.torch_mod), cast("Any", runtime.drafter)
    block_size, seq_len = drafter.config.block_size, int(cast("Any", context_features).shape[1])
    mask_rows = build_document_window_mask(
        anchor_position=block.anchor_pos,
        context_doc_ids=(0,) * seq_len,
        anchor_doc_id=0,
        block_size=block_size,
        context_window=getattr(drafter.config, "context_window", DEFAULT_CONTEXT_WINDOW),
    )
    attn_mask = (
        t_mod.tensor(mask_rows, dtype=t_mod.bool, device=runtime.device).unsqueeze(0).unsqueeze(0)
    )
    pos_ids = t_mod.arange(seq_len + block_size, dtype=t_mod.long, device=runtime.device)
    draft_ids = t_mod.tensor([block.draft_token_ids], dtype=t_mod.long, device=runtime.device)
    prev_ids = t_mod.tensor([block.prev_token_ids], dtype=t_mod.long, device=runtime.device)
    out = drafter(
        draft_token_ids=draft_ids,
        context_features=context_features,
        position_ids=pos_ids.unsqueeze(0),
        attention_mask=attn_mask,
        prev_token_ids=prev_ids,
    )
    end_pos = min(block.anchor_pos + block_size, seq_len)
    t_slice = cast("Any", teacher_m45)[:, block.anchor_pos : end_pos, :]
    if int(t_slice.shape[1]) < block_size:
        pad = block_size - int(t_slice.shape[1])
        t_slice = t_mod.cat([t_slice, t_slice[:, -1:, :].expand(-1, pad, -1)], dim=1)
    return (
        out["logits"].to(t_mod.float32),
        drafter.compute_teacher_logits(t_slice).to(t_mod.float32),
        out["confidence_logits"],
    )


def _compute_block_loss_tensor(
    runtime: _WorkerRuntime,
    context_features: object,
    teacher_m45: object,
    block: _AnchorBlock,
) -> tuple[object, float, int]:
    t_mod = cast("Any", runtime.torch_mod)
    functional = t_mod.nn.functional
    block_size = cast("Any", runtime.drafter).config.block_size
    draft_raw, teacher_raw, conf_logits = _forward_block_logits(
        runtime, context_features, teacher_m45, block
    )
    draft_logits = cast("Any", draft_raw)
    teacher_probs = functional.softmax(teacher_raw, dim=-1)
    draft_probs = functional.softmax(draft_logits, dim=-1)
    target_ids = t_mod.tensor([block.target_token_ids], dtype=t_mod.long, device=runtime.device)
    valid_t = t_mod.tensor([block.valid_mask], dtype=t_mod.float32, device=runtime.device)
    ce = functional.cross_entropy(
        draft_logits.reshape(-1, draft_logits.shape[-1]), target_ids.reshape(-1), reduction="none"
    ).reshape(1, block_size)
    tv = 0.5 * (teacher_probs - draft_probs).abs().sum(dim=-1)
    decay = t_mod.tensor(
        position_decay_weights(block_size), dtype=t_mod.float32, device=runtime.device
    ).unsqueeze(0)
    token_num = (decay * (CE_WEIGHT * ce + TV_WEIGHT * tv) * valid_t).sum()
    conf_num = t_mod.tensor(0.0, dtype=t_mod.float32, device=runtime.device)
    if conf_logits is not None:
        targets = (1.0 - tv.detach()).clamp(0.0, 1.0)
        conf_bce = functional.binary_cross_entropy_with_logits(
            cast("Any", conf_logits).to(t_mod.float32), targets, reduction="none"
        )
        conf_num = (decay * conf_bce * valid_t).sum()
    loss_sum = token_num + CONF_WEIGHT * conf_num
    return (
        cast("object", loss_sum),
        float(loss_sum.detach().item()),
        int(sum(block.valid_mask)),
    )


def _save_training_checkpoint(
    runtime: _WorkerRuntime,
    optimizer: object,
    checkpoint_dir: Path,
    train_cfg: TrainingRunConfig,
    state: _TrainLoopState,
) -> ExactResumeMetadata:
    _assert_teacher_norm_frozen(runtime.drafter)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cursor_str = f"sample={state.cursor_idx}:step={state.step}:tokens={state.tokens_seen}"
    metadata = ExactResumeMetadata(
        arm_name=train_cfg.arm_name,
        step=state.step,
        tokens_seen=state.tokens_seen,
        feature_slot_ids=tuple(slot.slot_id for slot in train_cfg.feature_set.slots),
        pre_fc_slot_norm=train_cfg.pre_fc_slot_norm,
        data_cursor_hash=hashlib.sha256(cursor_str.encode()).hexdigest(),
        teacher_norm_frozen=True,
        rng_state_hash=_build_rng_state_hash(runtime.torch_mod, state.step, train_cfg.seed),
    )
    cast("Any", runtime.torch_mod).save(
        {
            "model_state_dict": cast("Any", runtime.drafter).state_dict(),
            "optimizer_state_dict": cast("Any", optimizer).state_dict(),
            "step": state.step,
            "tokens_seen": state.tokens_seen,
            "sample_index": state.cursor_idx,
        },
        checkpoint_dir / CHECKPOINT_WEIGHTS_FILENAME,
    )
    save_resume_metadata(checkpoint_dir, metadata)
    return metadata


def _maybe_resume_checkpoint(
    runtime: _WorkerRuntime,
    optimizer: object,
    checkpoint_dir: Path,
    train_cfg: TrainingRunConfig,
) -> _TrainLoopState:
    meta_path = checkpoint_dir / RESUME_METADATA_FILENAME
    weights_path = checkpoint_dir / CHECKPOINT_WEIGHTS_FILENAME
    if not meta_path.is_file() or not weights_path.is_file():
        return _TrainLoopState(step=0, tokens_seen=0, cursor_idx=0)
    metadata = load_and_verify_resume_metadata(
        checkpoint_dir, train_cfg.feature_set, train_cfg.pre_fc_slot_norm
    )
    payload = cast("Any", runtime.torch_mod).load(weights_path, map_location=runtime.device)
    cast("Any", runtime.drafter).load_state_dict(payload["model_state_dict"])
    cast("Any", optimizer).load_state_dict(payload["optimizer_state_dict"])
    _assert_teacher_norm_frozen(runtime.drafter)
    return _TrainLoopState(metadata.step, metadata.tokens_seen, int(payload.get("sample_index", 0)))


def _iter_split_samples(reader: FeatureCacheReader, split: str) -> list[CachedSampleView]:
    samples: list[CachedSampleView] = []
    index = 0
    while True:
        try:
            sample = reader.read_sample(index)
        except IndexError:
            break
        if sample.split == split:
            samples.append(sample)
        index += 1
    return samples


def _step_optimizer(
    runtime: _WorkerRuntime,
    optimizer: object,
    micro_tensors: list[object],
    micro_pairs: list[tuple[float, int]],
    max_grad_norm: float,
) -> float:
    mean_loss = accumulate_valid_count_loss(micro_pairs)
    total_valid = sum(count for _, count in micro_pairs)
    combined = cast("Any", micro_tensors[0])
    for tensor in micro_tensors[1:]:
        combined = combined + cast("Any", tensor)
    (combined / float(total_valid)).backward()
    trainable = [p for p in cast("Any", runtime.drafter).parameters() if p.requires_grad]
    cast("Any", runtime.torch_mod).nn.utils.clip_grad_norm_(trainable, max_grad_norm)
    cast("Any", optimizer).step()
    cast("Any", optimizer).zero_grad()
    return mean_loss


def _run_training_samples(  # noqa: PLR0913 - bundles training loop state and dependencies
    runtime: _WorkerRuntime,
    optimizer: object,
    samples: Sequence[CachedSampleView],
    train_cfg: TrainingRunConfig,
    checkpoint_dir: Path,
    state: _TrainLoopState,
) -> None:
    cast("Any", runtime.drafter).train()
    micro_tensors: list[object] = []
    micro_pairs: list[tuple[float, int]] = []
    width_units = train_cfg.feature_set.total_width_units
    for idx in range(state.cursor_idx, len(samples)):
        if state.tokens_seen >= train_cfg.total_tokens:
            break
        sample = samples[idx]
        ctx, teacher = _decode_sample_tensors(runtime, sample, width_units)
        for block in _extract_anchor_blocks(sample):
            loss_t, loss_sum, valid_count = _compute_block_loss_tensor(runtime, ctx, teacher, block)
            if valid_count == 0:
                continue
            micro_tensors.append(loss_t)
            micro_pairs.append((loss_sum, valid_count))
            state.tokens_seen += valid_count
            if len(micro_pairs) >= train_cfg.grad_accum_steps:
                state.final_loss = _step_optimizer(
                    runtime, optimizer, micro_tensors, micro_pairs, train_cfg.max_grad_norm
                )
                micro_tensors.clear()
                micro_pairs.clear()
                state.step += 1
                if state.step % train_cfg.checkpoint_every_steps == 0:
                    state.cursor_idx = idx + 1
                    _save_training_checkpoint(runtime, optimizer, checkpoint_dir, train_cfg, state)
            if state.tokens_seen >= train_cfg.total_tokens:
                break
        state.cursor_idx = idx + 1
    if micro_pairs:
        state.final_loss = _step_optimizer(
            runtime, optimizer, micro_tensors, micro_pairs, train_cfg.max_grad_norm
        )
        state.step += 1


def _execute_stage3_train_arm(  # noqa: PLR0913 - GPU worker configuration surface
    *,
    arm_name: str,
    serialized_slots: list[dict[str, Any]],
    cache_dir: str = f"{EXPERIMENT_MOUNT_PATH}/cache",
    checkpoints_root: str = f"{EXPERIMENT_MOUNT_PATH}/checkpoints",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    run_id: str = "stage3_train_H",
    stage: str = "stage_3",
    seed: int = DEFAULT_SEED,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    grad_accum_steps: int = DEFAULT_GRAD_ACCUM_STEPS,
    total_tokens: int = DEFAULT_TOTAL_TOKENS,
    pre_fc_slot_norm: str = "none",
    checkpoint_every_steps: int = DEFAULT_CHECKPOINT_EVERY_STEPS,
    verify_resume: bool = False,
    split: str = "train",
) -> dict[str, Any]:
    """GPU-only Stage 3 single-arm drafter trainer writing to ``/experiment/checkpoints/<arm>/``."""
    started = time.monotonic()
    norm_mode = _parse_pre_fc_norm(pre_fc_slot_norm)
    feature_set = deserialize_feature_set(arm_name, serialized_slots)
    train_cfg = TrainingRunConfig(
        arm_name=arm_name,
        feature_set=feature_set,
        seed=seed,
        learning_rate=learning_rate,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        total_tokens=total_tokens,
        pre_fc_slot_norm=norm_mode,
        checkpoint_every_steps=checkpoint_every_steps,
    )
    torch_mod = importlib.import_module("torch")
    device = _select_device(torch_mod)
    cast("Any", torch_mod).manual_seed(train_cfg.seed)
    frozen = _load_drafter_frozen_tensors(model_path, device=device)
    drafter = build_glm_dspark_drafter(train_cfg.to_drafter_config(), frozen).to(device)
    runtime = _WorkerRuntime(torch_mod=torch_mod, drafter=drafter, device=device)
    _assert_teacher_norm_frozen(drafter)
    trunk_hashes, fc_hashes = _apply_matched_shared_init(runtime, feature_set, train_cfg.seed)
    trainable = [param for param in drafter.parameters() if param.requires_grad]
    optimizer = cast("Any", torch_mod).optim.AdamW(
        trainable, lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )

    checkpoint_dir = Path(checkpoints_root) / arm_name
    before_gib = _directory_size_gib(checkpoint_dir)
    state = _maybe_resume_checkpoint(runtime, optimizer, checkpoint_dir, train_cfg)
    reader = FeatureCacheReader(Path(cache_dir), feature_set)
    resume_verified = False
    try:
        samples = _iter_split_samples(reader, split)
        if not samples:
            message = f"No cached samples found for split {split!r} in {cache_dir}."
            raise ValueError(message)
        _run_training_samples(runtime, optimizer, samples, train_cfg, checkpoint_dir, state)
        final_meta = _save_training_checkpoint(runtime, optimizer, checkpoint_dir, train_cfg, state)
        if verify_resume:
            reloaded = load_and_verify_resume_metadata(checkpoint_dir, feature_set, norm_mode)
            if reloaded != final_meta:
                message = f"Exact-resume verification mismatch: {reloaded} != {final_meta}."
                raise RuntimeError(message)
            resume_verified = True
    finally:
        reader.close()
        _commit_volume(_EXPERIMENT_VOLUME)

    after_gib = _directory_size_gib(checkpoint_dir)
    receipt = build_run_receipt(
        stage,
        run_id,
        time.monotonic() - started,
        incremental_volume_gib=max(0.0, after_gib - before_gib),
    )
    return {
        "receipt": asdict(receipt),
        "arm_name": arm_name,
        "step": state.step,
        "tokens_seen": state.tokens_seen,
        "final_loss": state.final_loss,
        "checkpoint_dir": str(checkpoint_dir),
        "resume_verified": resume_verified,
        "teacher_norm_frozen": True,
        "trunk_hashes": trunk_hashes,
        "fc_block_hashes": fc_hashes,
    }


def _evaluate_sample_blocks(
    runtime: _WorkerRuntime, sample: CachedSampleView, width_units: int
) -> list[AnchorEvalRecord]:
    functional = cast("Any", runtime.torch_mod).nn.functional
    ctx, teacher = _decode_sample_tensors(runtime, sample, width_units)
    block_size = cast("Any", runtime.drafter).config.block_size
    domain = sample.family.split("_", maxsplit=1)[0]
    records: list[AnchorEvalRecord] = []
    for block in _extract_anchor_blocks(sample, block_size=block_size):
        draft_logits, teacher_logits, _ = _forward_block_logits(runtime, ctx, teacher, block)
        draft_probs = functional.softmax(draft_logits, dim=-1)
        teacher_probs = functional.softmax(teacher_logits, dim=-1)
        tv = 0.5 * (teacher_probs - draft_probs).abs().sum(dim=-1).squeeze(0)
        overlaps = tuple(max(0.0, min(1.0, 1.0 - float(val))) for val in tv.tolist())
        records.append(
            AnchorEvalRecord(
                sample.family, domain, block.anchor_pos, block.full_eight_eligible, overlaps
            )
        )
    return records


def _execute_stage3_offline_eval_arm(  # noqa: PLR0913 - remote GPU worker configuration surface
    *,
    arm_name: str,
    serialized_slots: list[dict[str, Any]],
    cache_dir: str = f"{EXPERIMENT_MOUNT_PATH}/cache",
    checkpoints_root: str = f"{EXPERIMENT_MOUNT_PATH}/checkpoints",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    run_id: str = "stage3_eval_H",
    stage: str = "stage_3",
    pre_fc_slot_norm: str = "none",
    split: str = "val",
    long_context_threshold: int = 2048,
) -> dict[str, Any]:
    """GPU-only Stage 3 held-out offline evaluator for one trained drafter arm."""
    started = time.monotonic()
    norm_mode = _parse_pre_fc_norm(pre_fc_slot_norm)
    feature_set = deserialize_feature_set(arm_name, serialized_slots)
    checkpoint_dir = Path(checkpoints_root) / arm_name
    load_and_verify_resume_metadata(checkpoint_dir, feature_set, norm_mode)

    torch_mod = importlib.import_module("torch")
    device = _select_device(torch_mod)
    frozen = _load_drafter_frozen_tensors(model_path, device=device)
    drafter = build_glm_dspark_drafter(
        GlmDrafterConfig(feature_set=feature_set, pre_fc_slot_norm=norm_mode), frozen
    ).to(device)
    payload = cast("Any", torch_mod).load(
        checkpoint_dir / CHECKPOINT_WEIGHTS_FILENAME, map_location=device
    )
    drafter.load_state_dict(payload["model_state_dict"])
    _assert_teacher_norm_frozen(drafter)
    drafter.eval()
    runtime = _WorkerRuntime(torch_mod=torch_mod, drafter=drafter, device=device)

    reader = FeatureCacheReader(Path(cache_dir), feature_set)
    records: list[AnchorEvalRecord] = []
    try:
        samples = _iter_split_samples(reader, split)
        if not samples:
            message = f"No cached samples found for split {split!r} in {cache_dir}."
            raise ValueError(message)
        with cast("Any", torch_mod).no_grad():
            for sample in samples:
                records.extend(
                    _evaluate_sample_blocks(runtime, sample, feature_set.total_width_units)
                )
    finally:
        reader.close()
        _commit_volume(_EXPERIMENT_VOLUME)

    report = summarize_offline_arm(arm_name, records, long_context_threshold=long_context_threshold)
    receipt = build_run_receipt(stage, run_id, time.monotonic() - started)
    return {
        "receipt": asdict(receipt),
        "arm_name": arm_name,
        "checkpoint_dir": str(checkpoint_dir),
        "report": asdict(report),
    }


def _offline_report_from_dict(raw: Mapping[str, Any]) -> OfflineArmReport:
    return OfflineArmReport(
        arm_name=str(raw["arm_name"]),
        s_tau=float(raw["s_tau"]),
        survival_by_pos=tuple(float(val) for val in raw["survival_by_pos"]),
        mean_overlap_by_pos=tuple(float(val) for val in raw["mean_overlap_by_pos"]),
        eligible_anchor_count=int(raw["eligible_anchor_count"]),
        censored_block_count=int(raw["censored_block_count"]),
        by_domain_s_tau={str(k): float(v) for k, v in raw["by_domain_s_tau"].items()},
        by_length_bin_s_tau={str(k): float(v) for k, v in raw["by_length_bin_s_tau"].items()},
        family_s_tau={str(k): float(v) for k, v in raw["family_s_tau"].items()},
    )


def _verify_wave_shared_init(results_by_arm: Mapping[str, dict[str, Any]]) -> None:
    arm_names = list(results_by_arm)
    if len(arm_names) < 2:  # noqa: PLR2004
        return
    ref = results_by_arm[arm_names[0]]
    if "trunk_hashes" not in ref or "fc_block_hashes" not in ref:
        return
    for name in arm_names[1:]:
        candidate = results_by_arm[name]
        if "trunk_hashes" in candidate and "fc_block_hashes" in candidate:
            assert_matched_shared_init(
                ref["trunk_hashes"],
                candidate["trunk_hashes"],
                ref["fc_block_hashes"],
                candidate["fc_block_hashes"],
            )


def _build_train_worker_kwargs(  # noqa: PLR0913 - bundles worker kwargs across controllers
    *,
    arm_name: str,
    serialized_slots: list[dict[str, Any]],
    cache_dir: str,
    checkpoints_root: str,
    model_path: str,
    run_id: str,
    stage: str,
    seed: int,
    learning_rate: float,
    batch_size: int,
    grad_accum_steps: int,
    total_tokens: int,
    pre_fc_slot_norm: str,
    checkpoint_every_steps: int,
    verify_resume: bool,
) -> dict[str, Any]:
    return {
        "arm_name": arm_name,
        "serialized_slots": serialized_slots,
        "cache_dir": cache_dir,
        "checkpoints_root": checkpoints_root,
        "model_path": model_path,
        "run_id": run_id,
        "stage": stage,
        "seed": seed,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "total_tokens": total_tokens,
        "pre_fc_slot_norm": pre_fc_slot_norm,
        "checkpoint_every_steps": checkpoint_every_steps,
        "verify_resume": verify_resume,
    }


def run_stage3_arm(  # noqa: PLR0913 - Modal CLI local entrypoint flags
    arm: str = "H",
    verify_resume: bool = False,  # noqa: FBT001, FBT002 - Modal CLI flag
    candidate_c: str | None = None,
    cache_dir: str = f"{EXPERIMENT_MOUNT_PATH}/cache",
    checkpoints_root: str = f"{EXPERIMENT_MOUNT_PATH}/checkpoints",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    budget_file: str = "artifacts/budget.json",
    gates_file: str = "artifacts/gates.json",
    artifacts_dir: str = DEFAULT_ARTIFACTS_DIR,
    run_id: str | None = None,
    estimated_usd: float = DEFAULT_TRAIN_ESTIMATED_USD,
    stage: str = "stage_3",
    seed: int = DEFAULT_SEED,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    grad_accum_steps: int = DEFAULT_GRAD_ACCUM_STEPS,
    total_tokens: int = DEFAULT_TOTAL_TOKENS,
    pre_fc_slot_norm: str = "none",
    checkpoint_every_steps: int = DEFAULT_CHECKPOINT_EVERY_STEPS,
) -> dict[str, Any]:
    """Local controller: reserve budget, train one Stage 3 arm, commit ledger & Gate 3a."""
    feature_set = _resolve_single_arm(arm, candidate_c)
    serialized_slots = serialize_feature_set(feature_set)
    resolved_run_id = run_id or f"stage3_train_{arm}"
    ledger = BudgetLedger(Path(budget_file), experiment_id=DEFAULT_EXPERIMENT_ID)
    result_box: dict[str, dict[str, Any]] = {}

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        kwargs = _build_train_worker_kwargs(
            arm_name=feature_set.name,
            serialized_slots=serialized_slots,
            cache_dir=cache_dir,
            checkpoints_root=checkpoints_root,
            model_path=model_path,
            run_id=dispatched_id,
            stage=stage,
            seed=seed,
            learning_rate=learning_rate,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            total_tokens=total_tokens,
            pre_fc_slot_norm=pre_fc_slot_norm,
            checkpoint_every_steps=checkpoint_every_steps,
            verify_resume=verify_resume,
        )
        payload = _invoke_remote(_remote_stage3_train_arm, timeout_s, kwargs)
        result_box[dispatched_id] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(ledger, stage, [(resolved_run_id, estimated_usd)], _dispatch)
    result = result_box[resolved_run_id]
    _atomic_write_json(Path(artifacts_dir) / f"{resolved_run_id}.json", result)
    if verify_resume:
        if not result.get("resume_verified"):
            message = f"Gate 3a failed: resume_verified was not True for arm {arm!r}."
            raise RuntimeError(message)
        GateLedger(Path(gates_file)).record_pass(
            "gate_3a_single_arm_resume",
            evidence=(
                f"arm={arm} step={result['step']} tokens_seen={result['tokens_seen']} "
                f"checkpoint_dir={result['checkpoint_dir']}"
            ),
        )
    return result


def run_stage3_parallel_arms(  # noqa: PLR0913 - Modal CLI local entrypoint flags
    candidate_c: str | None = None,
    skip_arms: str = "H",
    cache_dir: str = f"{EXPERIMENT_MOUNT_PATH}/cache",
    checkpoints_root: str = f"{EXPERIMENT_MOUNT_PATH}/checkpoints",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    budget_file: str = "artifacts/budget.json",
    gates_file: str = "artifacts/gates.json",
    artifacts_dir: str = DEFAULT_ARTIFACTS_DIR,
    run_prefix: str = "stage3_train",
    estimated_usd_per_arm: float = DEFAULT_TRAIN_ESTIMATED_USD,
    stage: str = "stage_3",
    max_workers: int | None = None,
    seed: int = DEFAULT_SEED,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    grad_accum_steps: int = DEFAULT_GRAD_ACCUM_STEPS,
    total_tokens: int = DEFAULT_TOTAL_TOKENS,
    pre_fc_slot_norm: str = "none",
    checkpoint_every_steps: int = DEFAULT_CHECKPOINT_EVERY_STEPS,
) -> dict[str, Any]:
    """Local controller: deduplicate arms and fan out remaining 6-7 arms concurrently."""
    GateLedger(Path(gates_file)).assert_prerequisite_passed("gate_3b_all_arms_ranked")
    all_arms = resolve_stage3_arms(Path(candidate_c) if candidate_c is not None else None)
    excluded = {token.strip() for token in skip_arms.split(",") if token.strip()}
    target_arms = tuple(arm for arm in all_arms if arm.name not in excluded)
    if not target_arms:
        message = "No remaining Stage 3 arms to launch after applying skip_arms."
        raise ValueError(message)

    arm_by_run_id = {f"{run_prefix}_{arm.name}": arm for arm in target_arms}
    slots_by_run_id = {rid: serialize_feature_set(arm) for rid, arm in arm_by_run_id.items()}
    run_specs = [(rid, estimated_usd_per_arm) for rid in arm_by_run_id]
    ledger = BudgetLedger(Path(budget_file), experiment_id=DEFAULT_EXPERIMENT_ID)
    results_by_arm: dict[str, dict[str, Any]] = {}

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        arm = arm_by_run_id[dispatched_id]
        kwargs = _build_train_worker_kwargs(
            arm_name=arm.name,
            serialized_slots=slots_by_run_id[dispatched_id],
            cache_dir=cache_dir,
            checkpoints_root=checkpoints_root,
            model_path=model_path,
            run_id=dispatched_id,
            stage=stage,
            seed=seed,
            learning_rate=learning_rate,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            total_tokens=total_tokens,
            pre_fc_slot_norm=pre_fc_slot_norm,
            checkpoint_every_steps=checkpoint_every_steps,
            verify_resume=False,
        )
        payload = _invoke_remote(_remote_stage3_train_arm, timeout_s, kwargs)
        results_by_arm[arm.name] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(ledger, stage, run_specs, _dispatch, max_workers=max_workers)
    _verify_wave_shared_init(results_by_arm)

    artifacts_root = Path(artifacts_dir)
    for arm in target_arms:
        _atomic_write_json(
            artifacts_root / f"{run_prefix}_{arm.name}.json", results_by_arm[arm.name]
        )
    summary = {
        "launched_arms": [arm.name for arm in target_arms],
        "deduplicated_suite": [arm.name for arm in all_arms],
        "skipped_arms": sorted(excluded),
        "results": {arm.name: results_by_arm[arm.name] for arm in target_arms},
    }
    _atomic_write_json(artifacts_root / f"{run_prefix}_wave_summary.json", summary)
    return summary


def _build_finalists_payload(
    rankings: Sequence[ArmRankingRow],
    arm_by_name: Mapping[str, FeatureSet],
    checkpoints_root: str,
    control_arm: str,
) -> dict[str, Any]:
    return {
        "control_arm": control_arm,
        "finalists": [
            {
                "rank": row.rank,
                "arm_name": row.arm_name,
                "s_tau": row.s_tau,
                "delta_vs_control_mean": row.delta_vs_control_mean,
                "delta_vs_control_lcb": row.delta_vs_control_lcb,
                "delta_vs_control_ucb": row.delta_vs_control_ucb,
                "checkpoint_dir": str(Path(checkpoints_root) / row.arm_name),
                "slots": serialize_feature_set(arm_by_name[row.arm_name]),
            }
            for row in rankings[:2]
        ],
    }


def run_stage3_parallel_offline_eval(  # noqa: PLR0913 - Modal CLI local entrypoint flags
    candidate_c: str | None = None,
    out_dir: str = DEFAULT_EVAL_OUT_DIR,
    cache_dir: str = f"{EXPERIMENT_MOUNT_PATH}/cache",
    checkpoints_root: str = f"{EXPERIMENT_MOUNT_PATH}/checkpoints",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    budget_file: str = "artifacts/budget.json",
    gates_file: str = "artifacts/gates.json",
    run_prefix: str = "stage3_eval",
    estimated_usd_per_arm: float = DEFAULT_EVAL_ESTIMATED_USD,
    stage: str = "stage_3",
    max_workers: int | None = None,
    control_arm: str = "H",
    pre_fc_slot_norm: str = "none",
    split: str = "val",
    long_context_threshold: int = 2048,
    bootstrap_seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Local controller: evaluate all Stage 3 arms in parallel, rank, and record Gate 3b."""
    all_arms = resolve_stage3_arms(Path(candidate_c) if candidate_c is not None else None)
    arm_by_name = {arm.name: arm for arm in all_arms}
    arm_by_run_id = {f"{run_prefix}_{arm.name}": arm for arm in all_arms}
    slots_by_run_id = {rid: serialize_feature_set(arm) for rid, arm in arm_by_run_id.items()}
    run_specs = [(rid, estimated_usd_per_arm) for rid in arm_by_run_id]
    ledger = BudgetLedger(Path(budget_file), experiment_id=DEFAULT_EXPERIMENT_ID)
    results_by_arm: dict[str, dict[str, Any]] = {}

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        arm = arm_by_run_id[dispatched_id]
        payload = _invoke_remote(
            _remote_stage3_offline_eval_arm,
            timeout_s,
            {
                "arm_name": arm.name,
                "serialized_slots": slots_by_run_id[dispatched_id],
                "cache_dir": cache_dir,
                "checkpoints_root": checkpoints_root,
                "model_path": model_path,
                "run_id": dispatched_id,
                "stage": stage,
                "pre_fc_slot_norm": pre_fc_slot_norm,
                "split": split,
                "long_context_threshold": long_context_threshold,
            },
        )
        results_by_arm[arm.name] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(ledger, stage, run_specs, _dispatch, max_workers=max_workers)
    reports = [_offline_report_from_dict(results_by_arm[arm.name]["report"]) for arm in all_arms]
    rankings = rank_stage3_arms(reports, control_name=control_arm, seed=bootstrap_seed)

    output_root = Path(out_dir)
    rankings_payload: dict[str, Any] = {
        "control_arm": control_arm,
        "split": split,
        "rankings": [asdict(row) for row in rankings],
        "arm_reports": {report.arm_name: asdict(report) for report in reports},
    }
    finalists_payload = _build_finalists_payload(
        rankings, arm_by_name, checkpoints_root, control_arm
    )
    _atomic_write_json(output_root / RANKINGS_FILENAME, rankings_payload)
    _atomic_write_json(output_root / FINALISTS_FILENAME, finalists_payload)
    top2_names = ",".join(item["arm_name"] for item in finalists_payload["finalists"])
    GateLedger(Path(gates_file)).record_pass(
        "gate_3b_all_arms_ranked",
        evidence=f"arms={len(rankings)} top2={top2_names} out_dir={out_dir}",
    )
    return {
        "rankings": rankings_payload["rankings"],
        "finalists": finalists_payload["finalists"],
        "rankings_path": str(output_root / RANKINGS_FILENAME),
        "finalists_path": str(output_root / FINALISTS_FILENAME),
    }


_MODAL = _try_import_modal()
_EXPERIMENT_VOLUME: Any | None = None
app: Any | None = None
_remote_stage3_train_arm: Any
_remote_stage3_offline_eval_arm: Any

if _MODAL is not None:
    app = _MODAL.App(APP_NAME)
    _IMAGE = build_modal_image()
    _EXPERIMENT_VOLUME = get_experiment_volume()
    _VOLUMES = {
        WEIGHTS_MOUNT_PATH: get_weights_volume(),
        EXPERIMENT_MOUNT_PATH: _EXPERIMENT_VOLUME,
    }
    _remote_stage3_train_arm = app.function(
        image=_IMAGE, gpu=modal_gpu_spec("stage_3"), volumes=_VOLUMES, timeout=14400
    )(_execute_stage3_train_arm)
    _remote_stage3_offline_eval_arm = app.function(
        image=_IMAGE, gpu=modal_gpu_spec("stage_3"), volumes=_VOLUMES, timeout=3600
    )(_execute_stage3_offline_eval_arm)
    run_stage3_arm = app.local_entrypoint(name="run_stage3_arm")(run_stage3_arm)
    run_stage3_parallel_arms = app.local_entrypoint(name="run_stage3_parallel_arms")(
        run_stage3_parallel_arms
    )
    run_stage3_parallel_offline_eval = app.local_entrypoint(
        name="run_stage3_parallel_offline_eval"
    )(run_stage3_parallel_offline_eval)
else:
    _remote_stage3_train_arm = _execute_stage3_train_arm
    _remote_stage3_offline_eval_arm = _execute_stage3_offline_eval_arm


__all__ = [
    "APP_NAME",
    "CHECKPOINT_WEIGHTS_FILENAME",
    "DEFAULT_ARTIFACTS_DIR",
    "DEFAULT_EVAL_ESTIMATED_USD",
    "DEFAULT_EVAL_OUT_DIR",
    "DEFAULT_TRAIN_ESTIMATED_USD",
    "FINALISTS_FILENAME",
    "RANKINGS_FILENAME",
    "app",
    "deserialize_feature_set",
    "load_candidate_c_feature_set",
    "resolve_stage3_arms",
    "run_stage3_arm",
    "run_stage3_parallel_arms",
    "run_stage3_parallel_offline_eval",
    "serialize_feature_set",
]
