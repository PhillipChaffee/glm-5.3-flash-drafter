"""Modal Stage 3 parallel drafter training and offline held-out evaluation workers."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from glm_flash_drafter import budget as _budget
from glm_flash_drafter import drafter as _drafter
from glm_flash_drafter import objectives as _objectives
from glm_flash_drafter import offline_eval as _offline
from glm_flash_drafter import trainer as _trainer
from glm_flash_drafter.drafter import GlmDrafterConfig, build_glm_dspark_drafter
from glm_flash_drafter.feature_cache import CachedSampleView, FeatureCacheReader
from glm_flash_drafter.features import HIDDEN_SIZE, FeatureSet
from glm_flash_drafter.target_adapter import load_frozen_target_tensors
from gpu.modal_workers import common as _common
from gpu.modal_workers import stage3_checkpoint as _checkpoint
from gpu.modal_workers.common import (
    DEFAULT_TARGET_MODEL_PATH,
    EXPERIMENT_MOUNT_PATH,
    RunReceipt,
    build_run_receipt,
    execute_budgeted_wave,
    modal_gpu_spec,
)
from gpu.modal_workers.native_capture import (
    NATIVE_CAPTURE_MANIFEST,
    NativeCaptureReader,
    NativeCaptureSample,
)
from gpu.modal_workers.stage3_checkpoint import CHECKPOINT_WEIGHTS_FILENAME
from gpu.modal_workers.stage3_specs import (
    deserialize_feature_set,
    load_candidate_c_feature_set,
    resolve_stage3_arms,
    serialize_feature_set,
)
from gpu.modal_workers.stage3_specs import parse_pre_fc_norm as _parse_pre_fc_norm
from gpu.modal_workers.stage3_specs import resolve_single_arm as _resolve_single_arm

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterator, Mapping, Sequence

APP_NAME = "glm53-layer-stream-exp1-stage3"
DEFAULT_ARTIFACTS_DIR = "artifacts/runs"
DEFAULT_EVAL_OUT_DIR = "artifacts/runs/stage3_eval"
DEFAULT_TRAIN_ESTIMATED_USD = 40.0
DEFAULT_EVAL_ESTIMATED_USD = 8.0
RANKINGS_FILENAME = "stage3_arm_rankings.json"
FINALISTS_FILENAME = "top2_finalists.json"

_BYTES_PER_GIB = 1024.0**3
_EXPOSURES_PER_NATIVE_MILESTONE = 10_000_000
type _TrainingSample = CachedSampleView | NativeCaptureSample
type _TrainingReader = FeatureCacheReader | NativeCaptureReader
_TrainLoopState = _checkpoint.TrainLoopState


@dataclass(frozen=True)
class _WorkerRuntime:
    torch_mod: types.ModuleType
    drafter: object
    device: str
    read_feature_set: FeatureSet | None = None
    reduce_flags: tuple[bool, ...] = ()
    training_stream_sha256: str | None = None


@dataclass(frozen=True)
class _AnchorBlock:
    anchor_pos: int
    draft_token_ids: tuple[int, ...]
    target_token_ids: tuple[int, ...]
    prev_token_ids: tuple[int, ...]
    valid_mask: tuple[int, ...]
    full_eight_eligible: bool


def _try_import_modal() -> types.ModuleType | None:
    try:
        return importlib.import_module("modal")
    except ImportError:
        return None


_directory_size_gib = _common.directory_size_gib
_commit_volume = _common.commit_volume
_atomic_write_json = _common.atomic_write_json
_receipt_from_payload = _common.receipt_from_payload


_invoke_remote = _common.invoke_remote


def _select_device(torch_mod: types.ModuleType) -> str:
    cuda = getattr(torch_mod, "cuda", None)
    return (
        "cuda"
        if cuda and callable(getattr(cuda, "is_available", None)) and cuda.is_available()
        else "cpu"
    )


def _load_drafter_frozen_tensors(model_path: str, *, device: str) -> dict[str, Any]:
    model_dir = Path(model_path)
    raw = load_frozen_target_tensors(
        model_dir, model_dir / "model.safetensors.index.json", framework="pt", device=device
    )
    return {
        "embed_tokens": raw["model.language_model.embed_tokens.weight"],
        "lm_head": raw["lm_head.weight"],
        "teacher_norm": raw["model.language_model.norm.weight"],
    }


def _tensor_sha256(torch_mod: types.ModuleType, tensor: object) -> str:
    t_mod = cast("Any", torch_mod)
    detached = cast("Any", tensor).detach().to(device="cpu", dtype=t_mod.float32).contiguous()
    return hashlib.sha256(bytes(detached.numpy().tobytes())).hexdigest()


def _derive_param_seed(param_name: str, base_seed: int) -> int:
    key = json.dumps([base_seed, "trunk", param_name], separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & ((1 << 63) - 1)


def _init_normal_seeded(torch_mod: types.ModuleType, param: object, seed: int) -> None:
    t, p = cast("Any", torch_mod), cast("Any", param)
    gen = t.Generator(device="cpu")
    gen.manual_seed(seed)
    buf = t.empty(tuple(p.shape), dtype=t.float32)
    buf.normal_(mean=0.0, std=0.02, generator=gen)
    p.copy_(buf.to(device=p.device, dtype=p.dtype))


def _apply_matched_shared_init(
    runtime: _WorkerRuntime, feature_set: FeatureSet, base_seed: int
) -> tuple[dict[str, str], dict[str, str]]:
    t_mod, drafter = cast("Any", runtime.torch_mod), cast("Any", runtime.drafter)
    fc_weight, hidden = drafter.fc.weight, drafter.config.hidden_size
    fc_hashes: dict[str, str] = {}
    trunk_hashes: dict[str, str] = {}
    with t_mod.no_grad():
        for name, param in drafter.named_parameters():
            if name.startswith(("fc.", "pre_fc_norms.")):
                continue
            if param.requires_grad:
                if len(param.shape) == 1 and "norm" in name:
                    param.fill_(1.0)
                elif name.endswith(".bias"):
                    param.zero_()
                else:
                    _init_normal_seeded(
                        runtime.torch_mod, param, _derive_param_seed(name, base_seed)
                    )
            trunk_hashes[name] = _tensor_sha256(runtime.torch_mod, param)
        col = 0
        for slot in feature_set.slots:
            cols = slot.width_units * hidden
            col_slice = fc_weight[:, col : col + cols]
            _init_normal_seeded(
                runtime.torch_mod,
                col_slice,
                _trainer.derive_feature_block_seed(slot, base_seed=base_seed),
            )
            fc_hashes[slot.slot_id] = _tensor_sha256(runtime.torch_mod, col_slice)
            col += cols
    return trunk_hashes, fc_hashes


def _assert_teacher_norm_frozen(drafter: object) -> None:
    params = list(cast("Any", drafter).teacher_norm.parameters())
    if not params or any(bool(p.requires_grad) for p in params):
        msg = "teacher_norm must remain frozen (requires_grad=False)."
        raise RuntimeError(msg)


def _decode_sample_tensors(
    runtime: _WorkerRuntime, sample: _TrainingSample, width_units: int
) -> tuple[object, object]:
    if isinstance(sample, NativeCaptureSample):
        states = sample.hidden_states.to(device=runtime.device)
        return states.flatten(1).unsqueeze(0), states[:, -1, :].unsqueeze(0)
    t, seq_len = cast("Any", runtime.torch_mod), len(sample.token_ids)
    if runtime.read_feature_set is not None and any(runtime.reduce_flags):
        decoded = cast(
            "Any",
            _common.decode_sample_features(
                sample.feature_bytes,
                seq_len,
                runtime.read_feature_set,
                runtime.reduce_flags,
                HIDDEN_SIZE,
                t,
            ),
        )
        ctx = decoded.to(device=runtime.device).reshape(1, seq_len, -1)
    else:
        feat = (
            t.frombuffer(bytearray(sample.feature_bytes), dtype=t.uint16).clone().view(t.bfloat16)
        )
        ctx = (
            feat.reshape((width_units, seq_len, HIDDEN_SIZE))
            .to(device=runtime.device)
            .permute(1, 0, 2)
            .reshape(1, seq_len, -1)
        )
    t_raw = t.frombuffer(bytearray(sample.teacher_bytes), dtype=t.uint16).clone().view(t.bfloat16)
    return cast("object", ctx), cast(
        "object", t_raw.reshape((1, seq_len, HIDDEN_SIZE)).to(device=runtime.device)
    )


def _build_rng_state_hash(torch_mod: types.ModuleType, _step: int, _seed: int) -> str:
    return _checkpoint.rng_state_hash(*_checkpoint.capture_rng_states(torch_mod))


def _extract_anchor_blocks(
    sample: _TrainingSample,
    block_size: int = _drafter.DEFAULT_BLOCK_SIZE,
    mask_token_id: int = _drafter.DEFAULT_MASK_TOKEN_ID,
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
        anchor_idx = pos - 1
        anchor_tok = sample.token_ids[anchor_idx]
        blocks.append(
            _AnchorBlock(
                anchor_pos=anchor_idx,
                draft_token_ids=(anchor_tok, *([mask_token_id] * (block_size - 1))),
                target_token_ids=tuple(targets),
                prev_token_ids=(anchor_tok, *targets[:-1]),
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
    mask_rows = _drafter.build_document_window_mask(
        anchor_position=block.anchor_pos,
        context_doc_ids=(0,) * seq_len,
        anchor_doc_id=0,
        block_size=block_size,
        context_window=getattr(drafter.config, "context_window", _drafter.DEFAULT_CONTEXT_WINDOW),
    )
    attn_mask = (
        t_mod.tensor(mask_rows, dtype=t_mod.bool, device=runtime.device).unsqueeze(0).unsqueeze(0)
    )
    ctx_pos = t_mod.arange(seq_len, dtype=t_mod.long, device=runtime.device)
    draft_pos = t_mod.arange(
        block.anchor_pos, block.anchor_pos + block_size, dtype=t_mod.long, device=runtime.device
    )
    pos_ids = t_mod.cat([ctx_pos, draft_pos], dim=0).unsqueeze(0)
    draft_ids = t_mod.tensor([block.draft_token_ids], dtype=t_mod.long, device=runtime.device)
    prev_ids = t_mod.tensor([block.prev_token_ids], dtype=t_mod.long, device=runtime.device)
    out = drafter(
        draft_token_ids=draft_ids,
        context_features=context_features,
        position_ids=pos_ids,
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
    draft_logits, teacher_logits = cast("Any", draft_raw), cast("Any", teacher_raw)
    teacher_probs = functional.softmax(teacher_logits, dim=-1)
    draft_probs = functional.softmax(draft_logits, dim=-1)
    target_ids = teacher_logits.argmax(dim=-1)
    valid_t = t_mod.tensor([block.valid_mask], dtype=t_mod.float32, device=runtime.device)
    ce = functional.cross_entropy(
        draft_logits.reshape(-1, draft_logits.shape[-1]), target_ids.reshape(-1), reduction="none"
    ).reshape(1, block_size)
    tv = 0.5 * (teacher_probs - draft_probs).abs().sum(dim=-1)
    decay = t_mod.tensor(
        _objectives.position_decay_weights(block_size), dtype=t_mod.float32, device=runtime.device
    ).unsqueeze(0)
    token_num = (decay * (_objectives.CE_WEIGHT * ce + _objectives.TV_WEIGHT * tv) * valid_t).sum()
    conf_num = t_mod.tensor(0.0, dtype=t_mod.float32, device=runtime.device)
    if conf_logits is not None:
        targets = (1.0 - tv.detach()).clamp(0.0, 1.0)
        conf_bce = functional.binary_cross_entropy_with_logits(
            cast("Any", conf_logits).to(t_mod.float32), targets, reduction="none"
        )
        conf_num = (decay * conf_bce * valid_t).sum()
    loss_sum = token_num + _objectives.CONF_WEIGHT * conf_num
    return (
        cast("object", loss_sum),
        float(loss_sum.detach().item()),
        int(sum(block.valid_mask)),
    )


def _objective_sha256() -> str:
    """Bind resume to sampled history, teacher alignment, masks and the training objective."""
    parts: tuple[Callable[..., object], ...] = (
        _extract_anchor_blocks,
        _forward_block_logits,
        _compute_block_loss_tensor,
        _mask_block_to_ceiling,
    )
    return hashlib.sha256("\n".join(map(inspect.getsource, parts)).encode()).hexdigest()


def _training_checkpoint(
    runtime: _WorkerRuntime, optimizer: object, train_cfg: _trainer.TrainingRunConfig
) -> _checkpoint.TrainingCheckpoint:
    return _checkpoint.TrainingCheckpoint(
        runtime.torch_mod,
        runtime.drafter,
        optimizer,
        train_cfg,
        runtime.training_stream_sha256,
        _checkpoint.training_recipe_sha256(train_cfg, objective_sha256=_objective_sha256()),
    )


def _save_training_checkpoint(
    runtime: _WorkerRuntime,
    optimizer: object,
    checkpoint_dir: Path,
    train_cfg: _trainer.TrainingRunConfig,
    state: _TrainLoopState,
) -> _trainer.ExactResumeMetadata:
    _assert_teacher_norm_frozen(runtime.drafter)
    return _training_checkpoint(runtime, optimizer, train_cfg).save(checkpoint_dir, state)


def _maybe_resume_checkpoint(
    runtime: _WorkerRuntime,
    optimizer: object,
    checkpoint_dir: Path,
    train_cfg: _trainer.TrainingRunConfig,
) -> _TrainLoopState:
    state = _training_checkpoint(runtime, optimizer, train_cfg).resume(checkpoint_dir)
    _assert_teacher_norm_frozen(runtime.drafter)
    return state


def _snapshot_training_endpoint(  # noqa: PLR0913 - save context plus immutable destination and receipt
    runtime: _WorkerRuntime,
    optimizer: object,
    checkpoint_dir: Path,
    train_cfg: _trainer.TrainingRunConfig,
    *,
    endpoint_dir: Path,
    expected: _trainer.ExactResumeMetadata,
) -> Path:
    """Seal a verified rolling checkpoint at the requested cumulative ceiling."""
    return _training_checkpoint(runtime, optimizer, train_cfg).snapshot_endpoint(
        checkpoint_dir, endpoint_dir, expected
    )


def _stream_split_samples(
    reader: _TrainingReader, split: str, start_index: int = 0
) -> Iterator[tuple[int, _TrainingSample]]:
    if isinstance(reader, NativeCaptureReader):
        yield from reader.iter_split(split, start_index)
        return
    index = start_index
    while True:
        try:
            sample = reader.read_sample(index)
        except IndexError:
            return
        if sample.split == split:
            yield index, sample
        index += 1


def _run_optimizer_step(
    runtime: _WorkerRuntime,
    optimizer: object,
    step_items: Sequence[tuple[_TrainingSample, _AnchorBlock]],
    width_units: int,
    max_grad_norm: float,
) -> float:
    total_valid = sum(sum(block.valid_mask) for _, block in step_items)
    step_pairs: list[tuple[float, int]] = []
    decoded_sample_id: int | None = None
    ctx: object = None
    teacher: object = None
    for sample, block in step_items:
        if sample.sample_index != decoded_sample_id:
            ctx, teacher = _decode_sample_tensors(runtime, sample, width_units)
            decoded_sample_id = sample.sample_index
        loss_t, loss_sum, valid_count = _compute_block_loss_tensor(runtime, ctx, teacher, block)
        (cast("Any", loss_t) / float(total_valid)).backward()
        step_pairs.append((loss_sum, valid_count))
    mean_loss = _trainer.accumulate_valid_count_loss(step_pairs)
    trainable = [p for p in cast("Any", runtime.drafter).parameters() if p.requires_grad]
    cast("Any", runtime.torch_mod).nn.utils.clip_grad_norm_(
        trainable, max_grad_norm, error_if_nonfinite=True
    )
    cast("Any", optimizer).step()
    cast("Any", optimizer).zero_grad()
    return mean_loss


@dataclass
class _TrainingStepContext:
    runtime: _WorkerRuntime
    optimizer: object
    train_cfg: _trainer.TrainingRunConfig
    checkpoint_dir: Path
    state: _TrainLoopState
    width_units: int
    step_block_limit: int


def _mask_block_to_ceiling(
    block: _AnchorBlock, offset: int, remaining: int
) -> tuple[_AnchorBlock, int | None]:
    """Keep original draft offsets; the cursor names the first valid row still owed."""
    if not 0 <= offset < len(block.valid_mask) or not block.valid_mask[offset]:
        message = f"Training cursor offset {offset} does not name a supervised row."
        raise ValueError(message)
    valid = [i for i in range(offset, len(block.valid_mask)) if block.valid_mask[i]]
    next_offset = valid[remaining] if remaining < len(valid) else None
    if offset == 0 and next_offset is None:
        return block, None
    end = next_offset if next_offset is not None else len(block.valid_mask)
    mask = tuple(flag if offset <= i < end else 0 for i, flag in enumerate(block.valid_mask))
    return replace(block, valid_mask=mask), next_offset


def _advance_block_cursor(
    state: _TrainLoopState, sample_idx: int, b_idx: int, total_blocks: int, next_offset: int | None
) -> None:
    state.block_offset = next_offset or 0
    if next_offset is not None:
        state.cursor_idx, state.block_idx = sample_idx, b_idx
    elif b_idx + 1 < total_blocks:
        state.cursor_idx, state.block_idx = sample_idx, b_idx + 1
    else:
        state.cursor_idx, state.block_idx = sample_idx + 1, 0


def _apply_pending_step(
    ctx: _TrainingStepContext,
    pending: list[tuple[_TrainingSample, _AnchorBlock]],
    *,
    checkpoint: bool,
) -> None:
    ctx.state.final_loss = _run_optimizer_step(
        ctx.runtime, ctx.optimizer, pending, ctx.width_units, ctx.train_cfg.max_grad_norm
    )
    pending.clear()
    ctx.state.step += 1
    if checkpoint and ctx.state.step % ctx.train_cfg.checkpoint_every_steps == 0:
        _save_training_checkpoint(
            ctx.runtime, ctx.optimizer, ctx.checkpoint_dir, ctx.train_cfg, ctx.state
        )


def _consume_sample_blocks(
    ctx: _TrainingStepContext,
    sample_idx: int,
    sample: _TrainingSample,
    pending: list[tuple[_TrainingSample, _AnchorBlock]],
) -> bool:
    blocks = _extract_anchor_blocks(sample)
    state = ctx.state
    if (state.block_idx or state.block_offset) and (
        state.cursor_idx != sample_idx or state.block_idx >= len(blocks)
    ):
        message = "Training cursor does not name a block in the resumed sample."
        raise ValueError(message)
    for b_idx in range(state.block_idx, len(blocks)):
        block, next_offset = _mask_block_to_ceiling(
            blocks[b_idx], state.block_offset, ctx.train_cfg.total_tokens - state.tokens_seen
        )
        pending.append((sample, block))
        state.tokens_seen += sum(block.valid_mask)
        _advance_block_cursor(state, sample_idx, b_idx, len(blocks), next_offset)
        reached_limit = state.tokens_seen == ctx.train_cfg.total_tokens
        if len(pending) >= ctx.step_block_limit or reached_limit:
            _apply_pending_step(ctx, pending, checkpoint=True)
        if reached_limit:
            return True
    state.cursor_idx, state.block_idx, state.block_offset = sample_idx + 1, 0, 0
    return False


def _run_training_samples(  # noqa: PLR0913, PLR0917 - bundles training loop state and dependencies
    runtime: _WorkerRuntime,
    optimizer: object,
    sample_stream: Iterator[tuple[int, _TrainingSample]],
    train_cfg: _trainer.TrainingRunConfig,
    checkpoint_dir: Path,
    state: _TrainLoopState,
) -> int:
    if state.remaining_exposures(train_cfg.total_tokens) == 0:
        return 0
    cast("Any", runtime.drafter).train()
    ctx = _TrainingStepContext(
        runtime=runtime,
        optimizer=optimizer,
        train_cfg=train_cfg,
        checkpoint_dir=checkpoint_dir,
        state=state,
        width_units=train_cfg.feature_set.total_width_units,
        step_block_limit=train_cfg.batch_size * train_cfg.grad_accum_steps,
    )
    pending: list[tuple[_TrainingSample, _AnchorBlock]] = []
    seen_samples = 0

    for sample_idx, sample in sample_stream:
        seen_samples += 1
        if _consume_sample_blocks(ctx, sample_idx, sample, pending):
            break

    if pending:
        _apply_pending_step(ctx, pending, checkpoint=False)
    return seen_samples


def _open_training_data(
    cache_dir: Path, feature_set: FeatureSet, runtime: _WorkerRuntime
) -> tuple[_TrainingReader, _WorkerRuntime]:
    if (cache_dir / NATIVE_CAPTURE_MANIFEST).exists():
        if (cache_dir / "manifest.json").exists():
            message = "Ambiguous cache directory: contains both native and v3 manifests."
            raise ValueError(message)
        native = NativeCaptureReader(cache_dir, feature_set)
        return native, runtime
    read_set, flags = _common.resolve_fast_read_plan(cache_dir, feature_set)
    return FeatureCacheReader(cache_dir, read_set), replace(
        runtime, read_feature_set=read_set, reduce_flags=flags
    )


def _native_training_stream_sha256(reader: NativeCaptureReader, split: str) -> str:
    encoded = json.dumps([reader.manifest_sha256, split], separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _train_worker_to_checkpoint(  # noqa: PLR0913 - worker, optimizer, data and checkpoint contract
    runtime: _WorkerRuntime,
    optimizer: object,
    train_cfg: _trainer.TrainingRunConfig,
    cache_dir: Path,
    checkpoint_dir: Path,
    *,
    split: str,
    verify_resume: bool,
) -> tuple[_TrainLoopState, bool]:
    if split != "train":
        message = "Only the training split may enter the optimizer."
        raise ValueError(message)
    reader, runtime = _open_training_data(cache_dir, train_cfg.feature_set, runtime)
    endpoint = checkpoint_dir / "milestones" / str(train_cfg.total_tokens)
    try:
        if isinstance(reader, NativeCaptureReader):
            runtime = replace(
                runtime,
                training_stream_sha256=_native_training_stream_sha256(reader, split),
            )
        if endpoint.exists():
            state = _training_checkpoint(runtime, optimizer, train_cfg).resume_endpoint(endpoint)
            return state, verify_resume
        state = _maybe_resume_checkpoint(runtime, optimizer, checkpoint_dir, train_cfg)
        if isinstance(reader, NativeCaptureReader):
            _check_next_native_ceiling(checkpoint_dir, state, train_cfg.total_tokens)
        if state.tokens_seen < train_cfg.total_tokens:
            starting_count = state.tokens_seen
            stream = _stream_split_samples(reader, split, start_index=state.cursor_idx)
            _run_training_samples(runtime, optimizer, stream, train_cfg, checkpoint_dir, state)
            if state.tokens_seen > starting_count:
                _save_training_checkpoint(runtime, optimizer, checkpoint_dir, train_cfg, state)
        _require_exact_ceiling(state, train_cfg)
        # A restarted worker can seal an exact rolling save even if it crashed before publication.
        metadata = _trainer.load_and_verify_resume_metadata(
            checkpoint_dir, train_cfg.feature_set, train_cfg.pre_fc_slot_norm
        )
        _snapshot_training_endpoint(
            runtime, optimizer, checkpoint_dir, train_cfg, endpoint_dir=endpoint, expected=metadata
        )
        if verify_resume:
            _verify_worker_reload(runtime, optimizer, endpoint, train_cfg, state)
        return state, verify_resume
    finally:
        reader.close()
        _commit_volume(_EXPERIMENT_VOLUME)


def _require_exact_ceiling(state: _TrainLoopState, config: _trainer.TrainingRunConfig) -> None:
    if state.tokens_seen != config.total_tokens:
        message = (
            f"Training did not reach its checkpoint: {state.tokens_seen} of "
            f"{config.total_tokens} supervised exposures."
        )
        raise RuntimeError(message)


def _check_next_native_ceiling(directory: Path, state: _TrainLoopState, requested: int) -> None:
    interval = _EXPOSURES_PER_NATIVE_MILESTONE
    boundary = (state.tokens_seen // interval + 1) * interval
    if state.tokens_seen and state.tokens_seen % interval == 0:
        previous = directory / "milestones" / str(state.tokens_seen)
        if not _checkpoint.is_sealed_endpoint(previous):
            boundary = state.tokens_seen
    if requested > boundary:
        message = f"Stop and seal the native training milestone at {boundary} before continuing."
        raise ValueError(message)


def _verify_worker_reload(
    runtime: _WorkerRuntime,
    optimizer: object,
    checkpoint_dir: Path,
    config: _trainer.TrainingRunConfig,
    state: _TrainLoopState,
) -> None:
    rng_before = _build_rng_state_hash(runtime.torch_mod, state.step, config.seed)
    restored = _maybe_resume_checkpoint(runtime, optimizer, checkpoint_dir, config)
    if (
        restored != state
        or _build_rng_state_hash(runtime.torch_mod, restored.step, config.seed) != rng_before
    ):
        message = "Exact-resume verification mismatch after reloading checkpoint.pt."
        raise RuntimeError(message)


def _execute_stage3_train_arm(  # noqa: PLR0913 - GPU worker configuration surface
    *,
    arm_name: str,
    serialized_slots: list[dict[str, Any]],
    cache_dir: str = f"{EXPERIMENT_MOUNT_PATH}/cache",
    checkpoints_root: str = f"{EXPERIMENT_MOUNT_PATH}/checkpoints",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    run_id: str = "stage3_train_H",
    stage: str = "stage_3",
    seed: int = _trainer.DEFAULT_SEED,
    learning_rate: float = _trainer.DEFAULT_LEARNING_RATE,
    batch_size: int = _trainer.DEFAULT_BATCH_SIZE,
    grad_accum_steps: int = _trainer.DEFAULT_GRAD_ACCUM_STEPS,
    total_tokens: int = _trainer.DEFAULT_TOTAL_TOKENS,
    pre_fc_slot_norm: str = "none",
    checkpoint_every_steps: int = _trainer.DEFAULT_CHECKPOINT_EVERY_STEPS,
    verify_resume: bool = False,
    split: str = "train",
) -> dict[str, Any]:
    """GPU-only Stage 3 single-arm drafter trainer writing to ``/experiment/checkpoints/<arm>/``."""
    started = time.monotonic()
    norm_mode = _parse_pre_fc_norm(pre_fc_slot_norm)
    feature_set = deserialize_feature_set(arm_name, serialized_slots)
    train_cfg = _trainer.TrainingRunConfig(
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
    t_mod = cast("Any", torch_mod)
    device = _select_device(torch_mod)
    t_mod.manual_seed(train_cfg.seed)
    frozen = _load_drafter_frozen_tensors(model_path, device=device)
    drafter = build_glm_dspark_drafter(train_cfg.to_drafter_config(), frozen).to(
        device=device, dtype=t_mod.bfloat16
    )
    runtime = _WorkerRuntime(torch_mod=torch_mod, drafter=drafter, device=device)
    _assert_teacher_norm_frozen(drafter)
    trunk_hashes, fc_hashes = _apply_matched_shared_init(runtime, feature_set, train_cfg.seed)
    trainable = [param for param in drafter.parameters() if param.requires_grad]
    optimizer = t_mod.optim.AdamW(
        trainable, lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )

    checkpoint_dir = Path(checkpoints_root) / arm_name
    before_gib = _directory_size_gib(checkpoint_dir)
    state, resume_verified = _train_worker_to_checkpoint(
        runtime,
        optimizer,
        train_cfg,
        Path(cache_dir),
        checkpoint_dir,
        split=split,
        verify_resume=verify_resume,
    )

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
        "status": "stopped_at_ceiling",
        "step": state.step,
        "tokens_seen": state.tokens_seen,
        "next_cursor": {
            "sample_index": state.cursor_idx,
            "block_index": state.block_idx,
            "block_offset": state.block_offset,
        },
        "final_loss": state.final_loss,
        "checkpoint_dir": str(checkpoint_dir),
        "milestone_dir": str(checkpoint_dir / "milestones" / str(state.tokens_seen)),
        "resume_verified": resume_verified,
        "teacher_norm_frozen": True,
        "trunk_hashes": trunk_hashes,
        "fc_block_hashes": fc_hashes,
    }


def _finite_overlaps(
    distances: Sequence[float], record_id: str, anchor_pos: int
) -> tuple[float, ...]:
    if not all(math.isfinite(value) for value in distances):
        message = f"Non-finite TV distance for record {record_id!r} at anchor {anchor_pos}."
        raise ValueError(message)
    return tuple(max(0.0, min(1.0, 1.0 - value)) for value in distances)


def _evaluate_sample_blocks(
    runtime: _WorkerRuntime, sample: _TrainingSample, width_units: int
) -> list[_offline.AnchorEvalRecord]:
    functional = cast("Any", runtime.torch_mod).nn.functional
    ctx, teacher = _decode_sample_tensors(runtime, sample, width_units)
    block_size = cast("Any", runtime.drafter).config.block_size
    domain = (
        sample.domain
        if isinstance(sample, NativeCaptureSample)
        else sample.family.split("_", maxsplit=1)[0]
    )
    records: list[_offline.AnchorEvalRecord] = []
    for block in _extract_anchor_blocks(sample, block_size=block_size):
        draft_logits, teacher_logits, _ = _forward_block_logits(runtime, ctx, teacher, block)
        draft_probs = functional.softmax(draft_logits, dim=-1)
        teacher_probs = functional.softmax(teacher_logits, dim=-1)
        tv = 0.5 * (teacher_probs - draft_probs).abs().sum(dim=-1).squeeze(0)
        overlaps = _finite_overlaps(tv.tolist(), sample.record_id, block.anchor_pos)
        records.append(
            _offline.AnchorEvalRecord(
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
    milestone_exposures: int | None = None,
) -> dict[str, Any]:
    """GPU-only Stage 3 held-out offline evaluator for one trained drafter arm."""
    started = time.monotonic()
    norm_mode = _parse_pre_fc_norm(pre_fc_slot_norm)
    feature_set = deserialize_feature_set(arm_name, serialized_slots)
    torch_mod = importlib.import_module("torch")
    if milestone_exposures is None and (Path(cache_dir) / NATIVE_CAPTURE_MANIFEST).exists():
        message = "Native checkpoint evaluation requires an explicit milestone_exposures."
        raise ValueError(message)
    checkpoint_dir, checkpoint_meta, weights = _checkpoint.evaluation_checkpoint_weights(
        Path(checkpoints_root) / arm_name, torch_mod, feature_set, norm_mode, milestone_exposures
    )
    t_mod = cast("Any", torch_mod)
    device = _select_device(torch_mod)
    frozen = _load_drafter_frozen_tensors(model_path, device=device)
    drafter = build_glm_dspark_drafter(
        GlmDrafterConfig(feature_set=feature_set, pre_fc_slot_norm=norm_mode), frozen
    ).to(device=device, dtype=t_mod.bfloat16)
    drafter.load_state_dict(weights)
    del weights
    _assert_teacher_norm_frozen(drafter)
    drafter.eval()
    reader, runtime = _open_training_data(
        Path(cache_dir),
        feature_set,
        _WorkerRuntime(torch_mod=torch_mod, drafter=drafter, device=device),
    )
    records: list[_offline.AnchorEvalRecord] = []
    try:
        seen_samples = 0
        with t_mod.no_grad():
            for _, sample in _stream_split_samples(reader, split):
                seen_samples += 1
                records.extend(
                    _evaluate_sample_blocks(runtime, sample, feature_set.total_width_units)
                )
        if seen_samples == 0:
            message = f"No cached samples found for split {split!r} in {cache_dir}."
            raise ValueError(message)
    finally:
        reader.close()
        _commit_volume(_EXPERIMENT_VOLUME)

    report = _offline.summarize_offline_arm(
        arm_name, records, long_context_threshold=long_context_threshold
    )
    receipt = build_run_receipt(stage, run_id, time.monotonic() - started)
    return {
        "receipt": asdict(receipt),
        "arm_name": arm_name,
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_exposures": checkpoint_meta.tokens_seen,
        "report": asdict(report),
    }


def _offline_report_from_dict(raw: Mapping[str, Any]) -> _offline.OfflineArmReport:
    return _offline.OfflineArmReport(
        str(raw["arm_name"]),
        float(raw["s_tau"]),
        tuple(float(v) for v in raw["survival_by_pos"]),
        tuple(float(v) for v in raw["mean_overlap_by_pos"]),
        int(raw["eligible_anchor_count"]),
        int(raw["censored_block_count"]),
        {str(k): float(v) for k, v in raw["by_domain_s_tau"].items()},
        {str(k): float(v) for k, v in raw["by_length_bin_s_tau"].items()},
        {str(k): float(v) for k, v in raw["family_s_tau"].items()},
        {str(k): int(v) for k, v in raw.get("family_eligible_counts", {}).items()},
        {
            str(k): tuple(float(x) for x in values)
            for k, values in raw.get("family_survival_by_pos", {}).items()
        },
    )


def _verify_wave_shared_init(results_by_arm: Mapping[str, dict[str, Any]]) -> None:
    items = [r for r in results_by_arm.values() if "trunk_hashes" in r and "fc_block_hashes" in r]
    if len(items) < 2:  # noqa: PLR2004
        return
    ref = items[0]
    for cand in items[1:]:
        _trainer.assert_matched_shared_init(
            ref["trunk_hashes"],
            cand["trunk_hashes"],
            ref["fc_block_hashes"],
            cand["fc_block_hashes"],
        )


def run_stage3_arm(  # noqa: PLR0913, PLR0917 - Modal CLI local entrypoint flags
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
    seed: int = _trainer.DEFAULT_SEED,
    learning_rate: float = _trainer.DEFAULT_LEARNING_RATE,
    batch_size: int = _trainer.DEFAULT_BATCH_SIZE,
    grad_accum_steps: int = _trainer.DEFAULT_GRAD_ACCUM_STEPS,
    total_tokens: int = _trainer.DEFAULT_TOTAL_TOKENS,
    pre_fc_slot_norm: str = "none",
    checkpoint_every_steps: int = _trainer.DEFAULT_CHECKPOINT_EVERY_STEPS,
) -> dict[str, Any]:
    """Local controller: reserve budget, train one Stage 3 arm, commit ledger & Gate 3a."""
    if verify_resume:
        _budget.GateLedger(Path(gates_file)).assert_prerequisite_passed("gate_3a_single_arm_resume")
    feature_set = _resolve_single_arm(arm, candidate_c)
    resolved_run_id = run_id or f"stage3_train_{arm}"
    gpu_spec = modal_gpu_spec(stage)
    ledger = _budget.BudgetLedger(Path(budget_file), experiment_id=_budget.DEFAULT_EXPERIMENT_ID)
    result_box: dict[str, dict[str, Any]] = {}
    base_kw: dict[str, Any] = {
        "arm_name": feature_set.name,
        "serialized_slots": serialize_feature_set(feature_set),
        "cache_dir": cache_dir,
        "checkpoints_root": checkpoints_root,
        "model_path": model_path,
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

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        payload = _invoke_remote(
            _remote_stage3_train_arm,
            timeout_s,
            {**base_kw, "run_id": dispatched_id},
            gpu_spec=gpu_spec,
        )
        result_box[dispatched_id] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(ledger, stage, [(resolved_run_id, estimated_usd)], _dispatch)
    result = result_box[resolved_run_id]
    _atomic_write_json(Path(artifacts_dir) / f"{resolved_run_id}.json", result)
    if verify_resume:
        if not result.get("resume_verified"):
            message = f"Gate 3a failed: resume_verified was not True for arm {arm!r}."
            raise RuntimeError(message)
        ev = f"arm={arm} step={result['step']} tokens_seen={result['tokens_seen']}"
        _budget.GateLedger(Path(gates_file)).record_pass("gate_3a_single_arm_resume", evidence=ev)
    return result


def _load_init_check_map(
    results_by_arm: dict[str, dict[str, Any]],
    excluded: set[str],
    artifacts_root: Path,
    run_prefix: str,
) -> dict[str, dict[str, Any]]:
    init_check_map = dict(results_by_arm)
    for skipped_name in sorted(excluded):
        prior_path = artifacts_root / f"{run_prefix}_{skipped_name}.json"
        if prior_path.is_file():
            init_check_map[skipped_name] = json.loads(prior_path.read_text(encoding="utf-8"))
    return init_check_map


def run_stage3_parallel_arms(  # noqa: PLR0913, PLR0917 - Modal CLI local entrypoint flags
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
    seed: int = _trainer.DEFAULT_SEED,
    learning_rate: float = _trainer.DEFAULT_LEARNING_RATE,
    batch_size: int = _trainer.DEFAULT_BATCH_SIZE,
    grad_accum_steps: int = _trainer.DEFAULT_GRAD_ACCUM_STEPS,
    total_tokens: int = _trainer.DEFAULT_TOTAL_TOKENS,
    pre_fc_slot_norm: str = "none",
    checkpoint_every_steps: int = _trainer.DEFAULT_CHECKPOINT_EVERY_STEPS,
) -> dict[str, Any]:
    """Local controller: deduplicate arms and fan out remaining 6-7 arms concurrently."""
    _budget.GateLedger(Path(gates_file)).assert_prerequisite_passed("gate_3b_all_arms_ranked")
    all_arms = resolve_stage3_arms(Path(candidate_c) if candidate_c is not None else None)
    excluded = {token.strip() for token in skip_arms.split(",") if token.strip()}
    target_arms = tuple(arm for arm in all_arms if arm.name not in excluded)
    if not target_arms:
        message = "No remaining Stage 3 arms to launch after applying skip_arms."
        raise ValueError(message)

    arm_by_run_id = {f"{run_prefix}_{arm.name}": arm for arm in target_arms}
    slots_by_run_id = {rid: serialize_feature_set(arm) for rid, arm in arm_by_run_id.items()}
    run_specs = [(rid, estimated_usd_per_arm) for rid in arm_by_run_id]
    gpu_spec = modal_gpu_spec(stage)
    ledger = _budget.BudgetLedger(Path(budget_file), experiment_id=_budget.DEFAULT_EXPERIMENT_ID)
    results_by_arm: dict[str, dict[str, Any]] = {}
    base_kw: dict[str, Any] = {
        "cache_dir": cache_dir,
        "checkpoints_root": checkpoints_root,
        "model_path": model_path,
        "stage": stage,
        "seed": seed,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "total_tokens": total_tokens,
        "pre_fc_slot_norm": pre_fc_slot_norm,
        "checkpoint_every_steps": checkpoint_every_steps,
        "verify_resume": False,
    }

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        arm = arm_by_run_id[dispatched_id]
        kw = {
            **base_kw,
            "arm_name": arm.name,
            "serialized_slots": slots_by_run_id[dispatched_id],
            "run_id": dispatched_id,
        }
        payload = _invoke_remote(_remote_stage3_train_arm, timeout_s, kw, gpu_spec=gpu_spec)
        results_by_arm[arm.name] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(ledger, stage, run_specs, _dispatch, max_workers=max_workers)
    artifacts_root = Path(artifacts_dir)
    init_check_map = _load_init_check_map(results_by_arm, excluded, artifacts_root, run_prefix)
    _verify_wave_shared_init(init_check_map)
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


def run_stage3_parallel_offline_eval(  # noqa: PLR0913, PLR0917 - Modal CLI local entrypoint flags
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
    bootstrap_seed: int = _trainer.DEFAULT_SEED,
    milestone_exposures: int | None = None,
) -> dict[str, Any]:
    """Local controller: evaluate all Stage 3 arms in parallel, rank, and record Gate 3b."""
    _budget.GateLedger(Path(gates_file)).assert_prerequisite_passed("gate_3b_all_arms_ranked")
    all_arms = resolve_stage3_arms(Path(candidate_c) if candidate_c is not None else None)
    arm_by_name = {arm.name: arm for arm in all_arms}
    arm_by_run_id = {f"{run_prefix}_{arm.name}": arm for arm in all_arms}
    slots_by_run_id = {rid: serialize_feature_set(arm) for rid, arm in arm_by_run_id.items()}
    run_specs = [(rid, estimated_usd_per_arm) for rid in arm_by_run_id]
    gpu_spec = modal_gpu_spec(stage)
    ledger = _budget.BudgetLedger(Path(budget_file), experiment_id=_budget.DEFAULT_EXPERIMENT_ID)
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
                "milestone_exposures": milestone_exposures,
            },
            gpu_spec=gpu_spec,
        )
        results_by_arm[arm.name] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(ledger, stage, run_specs, _dispatch, max_workers=max_workers)
    reports = [_offline_report_from_dict(results_by_arm[arm.name]["report"]) for arm in all_arms]
    rankings = _offline.rank_stage3_arms(reports, control_name=control_arm, seed=bootstrap_seed)

    output_root = Path(out_dir)
    rankings_payload: dict[str, Any] = {
        "control_arm": control_arm,
        "split": split,
        "rankings": [asdict(row) for row in rankings],
        "arm_reports": {report.arm_name: asdict(report) for report in reports},
    }
    finalists = [
        {
            **asdict(row),
            "checkpoint_dir": str(Path(checkpoints_root) / row.arm_name),
            "slots": serialize_feature_set(arm_by_name[row.arm_name]),
        }
        for row in rankings[:2]
    ]
    finalists_payload: dict[str, Any] = {"control_arm": control_arm, "finalists": finalists}
    _atomic_write_json(output_root / RANKINGS_FILENAME, rankings_payload)
    _atomic_write_json(output_root / FINALISTS_FILENAME, finalists_payload)
    top2_names = ",".join(item["arm_name"] for item in finalists)
    _budget.GateLedger(Path(gates_file)).record_pass(
        "gate_3b_all_arms_ranked", evidence=f"arms={len(rankings)} top2={top2_names}"
    )
    return {
        "rankings": rankings_payload["rankings"],
        "finalists": finalists,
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
    _IMAGE = _common.build_modal_image()
    _EXPERIMENT_VOLUME = _common.get_experiment_volume()
    _VOLUMES = {
        _common.WEIGHTS_MOUNT_PATH: _common.get_weights_volume(),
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
