"""Modal Stage 2 parallel anchor-conditioned probe workers and local controllers."""

from __future__ import annotations

import importlib
import json
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from glm_flash_drafter.budget import (
    DEFAULT_EXPERIMENT_ID,
    BudgetLedger,
    GateLedger,
)
from glm_flash_drafter.feature_cache import (
    BF16_ELEMENT_BYTES,
    CachedSampleView,
    FeatureCacheReader,
)
from glm_flash_drafter.features import (
    HC_MULT,
    FeatureSet,
    FeatureSlot,
    StreamMode,
    build_capture_pool_plan,
)
from glm_flash_drafter.objectives import (
    CE_WEIGHT,
    TV_WEIGHT,
    compute_anchor_acceptance_proxy,
    position_decay_weights,
)
from glm_flash_drafter.probe_screen import (
    CandidateEval,
    GreedySelectionPolicy,
    ProbeConfig,
    align_anchor_probe_positions,
    compute_elsi_diagnostic,
    estimate_probe_params,
    run_greedy_feature_selection,
)
from glm_flash_drafter.target_adapter import (
    FROZEN_TARGET_TENSOR_KEYS,
    load_frozen_target_tensors,
)
from gpu.modal_workers.common import (
    DEFAULT_TARGET_MODEL_PATH,
    EXPERIMENT_MOUNT_PATH,
    WEIGHTS_MOUNT_PATH,
    RunReceipt,
    build_modal_image,
    build_run_receipt,
    decode_sample_features,
    execute_budgeted_wave,
    get_experiment_volume,
    get_weights_volume,
    modal_gpu_spec,
    resolve_fast_read_plan,
)

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Mapping, Sequence

APP_NAME = "glm53-layer-stream-exp1-stage2"
DEFAULT_OUT_DIR = f"artifacts/runs/{DEFAULT_EXPERIMENT_ID}"
DEFAULT_BUDGET_FILE = f"{DEFAULT_OUT_DIR}/budget.json"
DEFAULT_GATES_FILE = f"{DEFAULT_OUT_DIR}/gates.json"
DEFAULT_CACHE_DIR = f"{EXPERIMENT_MOUNT_PATH}/cache"
DEFAULT_FINALIST_SEEDS = "42,43,44"
DEFAULT_LONG_CONTEXT_THRESHOLD = 2048
_RMSNORM_EPS = 1e-5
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


def build_stage2_candidate_slots(*, include_concat4: bool = True) -> tuple[FeatureSlot, ...]:
    """Build the ordered Stage 2 candidate slot pool from the Tier A capture plan.

    Includes ``raw_mean``, all four individual streams, and optionally ``concat4`` for
    every full-stream decoder, plus ``raw_mean`` for each mean-only control decoder.

    Args:
        include_concat4: Whether to include 4-unit ``concat4`` candidates for full-stream
            decoders.

    Returns:
        Ordered tuple of unique ``FeatureSlot`` candidates.
    """
    plan = build_capture_pool_plan(full_stream_control=False)
    slots: list[FeatureSlot] = []
    for decoder_index in plan.full_stream_decoders:
        slots.append(FeatureSlot(decoder_index, "raw_mean"))
        slots.extend(
            FeatureSlot(decoder_index, stream_mode) for stream_mode in _STREAM_MODES[:HC_MULT]
        )
        if include_concat4:
            slots.append(FeatureSlot(decoder_index, "concat4"))
    slots.extend(
        FeatureSlot(decoder_index, "raw_mean") for decoder_index in plan.mean_only_decoders
    )
    return tuple(slots)


def serialize_slot(slot: FeatureSlot) -> dict[str, Any]:
    """Serialize a ``FeatureSlot`` into the JSON schema expected by ``load_candidate_c_slots``."""
    return {
        "decoder_index": slot.decoder_index,
        "stream_mode": slot.stream_mode,
        "normalization": slot.normalization,
        "slot_id": slot.slot_id,
    }


def deserialize_slots(slot_specs: Sequence[Mapping[str, Any]]) -> tuple[FeatureSlot, ...]:
    """Deserialize JSON slot dictionaries into validated ``FeatureSlot`` instances."""
    if not slot_specs:
        message = "slot_specs must be non-empty."
        raise ValueError(message)
    parsed: list[FeatureSlot] = []
    for entry in slot_specs:
        mode_key = str(entry["stream_mode"])
        if mode_key not in _VALID_STREAM_MODES:
            message = f"Unsupported stream_mode {mode_key!r}."
            raise ValueError(message)
        parsed.append(
            FeatureSlot(
                decoder_index=int(entry["decoder_index"]),
                stream_mode=_VALID_STREAM_MODES[mode_key],
                normalization=str(entry.get("normalization", "none")),
            )
        )
    return tuple(parsed)


def format_subset_id(slots: Sequence[FeatureSlot]) -> str:
    """Return a deterministic identifier joining canonical slot IDs with ``+``."""
    return "+".join(slot.slot_id for slot in slots)


def _parse_seed_list(raw_seeds: str) -> tuple[int, ...]:
    tokens = [item.strip() for item in raw_seeds.split(",") if item.strip()]
    if not tokens:
        message = "finalist_seeds must contain at least one integer seed."
        raise ValueError(message)
    return tuple(int(token) for token in tokens)


def _try_import_modal() -> types.ModuleType | None:
    try:
        return importlib.import_module("modal")
    except ImportError:
        return None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON to ``path`` via a same-directory temporary file."""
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


@dataclass(frozen=True)
class _AnchorExample:
    family: str
    anchor_pos: int
    feature_vec: Any
    anchor_token_id: int
    teacher_targets: Any


def _decode_bf16_matrix(
    raw_bytes: bytes,
    seq_len: int,
    width_units: int,
    hidden_size: int,
    torch_mod: object,
) -> object:
    """Decode slot-major bf16 bytes into a ``(seq_len, width_units * hidden_size)`` tensor."""
    expected_bytes = seq_len * width_units * hidden_size * BF16_ELEMENT_BYTES
    if len(raw_bytes) != expected_bytes:
        message = f"Expected {expected_bytes} bf16 bytes, got {len(raw_bytes)}."
        raise ValueError(message)
    torch = cast("Any", torch_mod)
    raw_buf = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint16)
    tensor = raw_buf.view(torch.bfloat16).reshape(width_units, seq_len, hidden_size)
    return cast(
        "object",
        tensor.transpose(0, 1).contiguous().reshape(seq_len, width_units * hidden_size),
    )


def _clone_tensor(tensor: object) -> object:
    """Clone a tensor slice so full-sequence cache buffers can be freed immediately."""
    clone_fn = getattr(tensor, "clone", None)
    if callable(clone_fn):
        return cast("object", clone_fn())
    return tensor


def _extract_sample_anchors(  # noqa: PLR0913, PLR0917 - cache sample decoding parameters
    sample: CachedSampleView,
    read_feature_set: FeatureSet,
    reduce_flags: tuple[bool, ...],
    hidden_size: int,
    horizons: int,
    torch_mod: object,
) -> list[_AnchorExample]:
    """Decode one cached sample, clone only active anchors, and drop full-sequence tensors."""
    seq_len = len(sample.token_ids)
    if seq_len < horizons + 1:
        return []
    features = cast(
        "Any",
        decode_sample_features(
            sample.feature_bytes,
            seq_len,
            read_feature_set,
            reduce_flags,
            hidden_size,
            torch_mod,
        ),
    )
    teacher = cast(
        "Any",
        _decode_bf16_matrix(sample.teacher_bytes, seq_len, 1, hidden_size, torch_mod),
    )
    examples: list[_AnchorExample] = []
    for anchor_pos in range(1, seq_len - horizons + 1):
        if not sample.loss_mask[anchor_pos]:
            continue
        feature_pos, anchor_tok_pos, target_positions = align_anchor_probe_positions(
            anchor_pos,
            seq_len,
            horizons=horizons,
        )
        start_t = target_positions[0]
        end_t = target_positions[-1] + 1
        examples.append(
            _AnchorExample(
                family=sample.family,
                anchor_pos=anchor_pos,
                feature_vec=_clone_tensor(features[feature_pos]),
                anchor_token_id=sample.token_ids[anchor_tok_pos],
                teacher_targets=_clone_tensor(teacher[start_t:end_t]),
            )
        )
    return examples


def _stream_split_anchor_examples(  # noqa: PLR0913 - streaming cache reader parameters
    cache_dir: Path,
    feature_set: FeatureSet,
    *,
    hidden_size: int,
    horizons: int,
    max_train_samples: int | None,
    max_eval_samples: int | None,
    torch_mod: object,
) -> tuple[list[_AnchorExample], list[_AnchorExample]]:
    """Stream train and val samples one at a time, retaining only active anchor slices."""
    train_examples: list[_AnchorExample] = []
    eval_examples: list[_AnchorExample] = []
    train_sample_count = 0
    val_sample_count = 0
    read_feature_set, reduce_flags = resolve_fast_read_plan(cache_dir, feature_set)
    reader = FeatureCacheReader(cache_dir, read_feature_set)
    try:
        sample_index = 0
        while True:
            try:
                sample = reader.read_sample(sample_index)
            except IndexError:
                break
            sample_index += 1
            if sample.split == "train" and (
                max_train_samples is None or train_sample_count < max_train_samples
            ):
                train_sample_count += 1
                train_examples.extend(
                    _extract_sample_anchors(
                        sample, read_feature_set, reduce_flags, hidden_size, horizons, torch_mod
                    )
                )
            elif sample.split == "val" and (
                max_eval_samples is None or val_sample_count < max_eval_samples
            ):
                val_sample_count += 1
                eval_examples.extend(
                    _extract_sample_anchors(
                        sample, read_feature_set, reduce_flags, hidden_size, horizons, torch_mod
                    )
                )
    finally:
        reader.close()
    if train_sample_count == 0:
        message = f"No train samples found in cache {cache_dir}."
        raise ValueError(message)
    if val_sample_count == 0:
        message = f"No val samples found in cache {cache_dir}."
        raise ValueError(message)
    return train_examples, eval_examples


def _build_shuffled_step_batches(
    num_examples: int,
    chunk_size: int,
    train_steps: int,
    seed: int,
) -> list[tuple[int, ...]]:
    """Build deterministically shuffled per-step anchor index batches across epochs."""
    rng = random.Random(seed)  # noqa: S311 - deterministic minibatch shuffling
    epoch_order = list(range(num_examples))
    rng.shuffle(epoch_order)
    cursor = 0
    batches: list[tuple[int, ...]] = []
    for _ in range(train_steps):
        batch: list[int] = []
        while len(batch) < chunk_size:
            if cursor >= num_examples:
                epoch_order = list(range(num_examples))
                rng.shuffle(epoch_order)
                cursor = 0
            take = min(chunk_size - len(batch), num_examples - cursor)
            batch.extend(epoch_order[cursor : cursor + take])
            cursor += take
        batches.append(tuple(batch))
    return batches


def _apply_rmsnorm(tensor: object, weight: object, torch_mod: object) -> object:
    """Apply target final RMSNorm in float32 and cast back to ``weight.dtype``."""
    t_any = cast("Any", tensor)
    w_any = cast("Any", weight)
    torch = cast("Any", torch_mod)
    tensor_f32 = t_any.float()
    inv_rms = torch.rsqrt(tensor_f32.pow(2).mean(dim=-1, keepdim=True) + _RMSNORM_EPS)
    return cast("object", (tensor_f32 * inv_rms).to(dtype=w_any.dtype) * w_any)


def _collate_anchor_chunk(
    chunk: Sequence[_AnchorExample],
    embed_weight: object,
    device: str,
    torch_mod: object,
) -> tuple[Any, Any, Any]:
    """Stack one micro-batch of anchors onto ``device``."""
    torch = cast("Any", torch_mod)
    embed_any = cast("Any", embed_weight)
    feats = torch.stack([ex.feature_vec for ex in chunk], dim=0).to(device=device)
    tok_ids = torch.tensor(
        [ex.anchor_token_id for ex in chunk],
        dtype=torch.long,
        device=device,
    )
    anchor_embeds = embed_any[tok_ids]
    teacher_h = torch.stack([ex.teacher_targets for ex in chunk], dim=0).to(device=device)
    return feats, anchor_embeds, teacher_h


def _train_probe_weights(  # noqa: PLR0913 - explicit GPU training hyperparameters
    train_examples: Sequence[_AnchorExample],
    *,
    feature_dim: int,
    hidden_size: int,
    config: ProbeConfig,
    seed: int,
    train_steps: int,
    learning_rate: float,
    frozen_tensors: Mapping[str, object],
    device: str,
    torch_mod: object,
) -> tuple[object, object]:
    """Train a 2-layer anchor-conditioned bottleneck probe with frozen target head."""
    torch = cast("Any", torch_mod)
    torch.manual_seed(seed)
    nn_mod = torch.nn
    functional = nn_mod.functional
    proj_in = nn_mod.Linear(
        feature_dim + hidden_size,
        config.bottleneck_rank,
        bias=False,
        device=device,
    )
    proj_out = nn_mod.Linear(
        config.bottleneck_rank,
        config.horizons * hidden_size,
        bias=False,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        [*proj_in.parameters(), *proj_out.parameters()],
        lr=learning_rate,
    )
    decay = torch.tensor(
        position_decay_weights(config.horizons),
        dtype=torch.float32,
        device=device,
    )
    embed_weight = frozen_tensors["model.language_model.embed_tokens.weight"]
    norm_weight = frozen_tensors["model.language_model.norm.weight"]
    lm_head_weight = cast("Any", frozen_tensors["lm_head.weight"])

    num_examples = len(train_examples)
    chunk_size = min(config.chunk_size_anchors, num_examples)
    vocab_size = int(lm_head_weight.shape[0])
    step_batches = _build_shuffled_step_batches(num_examples, chunk_size, train_steps, seed)
    for batch_indices in step_batches:
        chunk = [train_examples[idx] for idx in batch_indices]
        feats, anchor_embeds, teacher_h = _collate_anchor_chunk(
            chunk, embed_weight, device, torch_mod
        )
        with torch.no_grad():
            teacher_normed = _apply_rmsnorm(teacher_h, norm_weight, torch_mod)
            teacher_logits_f32 = functional.linear(teacher_normed, lm_head_weight).float()
            teacher_probs = functional.softmax(teacher_logits_f32, dim=-1)
            teacher_argmax = teacher_logits_f32.argmax(dim=-1)

        probe_input = torch.cat([feats.float(), anchor_embeds.float()], dim=-1)
        pred_hidden = proj_out(functional.silu(proj_in(probe_input))).reshape(
            len(chunk), config.horizons, hidden_size
        )
        pred_normed = _apply_rmsnorm(pred_hidden, norm_weight, torch_mod)
        draft_logits_f32 = functional.linear(pred_normed, lm_head_weight).float()
        draft_probs = functional.softmax(draft_logits_f32, dim=-1)

        ce = functional.cross_entropy(
            draft_logits_f32.reshape(-1, vocab_size),
            teacher_argmax.reshape(-1),
            reduction="none",
        ).reshape(len(chunk), config.horizons)
        tv = 0.5 * (teacher_probs - draft_probs).abs().sum(dim=-1)
        loss = (decay * (CE_WEIGHT * ce + TV_WEIGHT * tv)).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return cast("object", proj_in), cast("object", proj_out)


def _summarize_bucket(
    overlaps: Sequence[tuple[float, ...]],
    tvds: Sequence[float],
) -> dict[str, Any]:
    """Summarize ``S_tau``, mean TVD, and anchor count for one context-length bucket."""
    if not overlaps:
        return {"s_tau": None, "mean_tvd": None, "num_anchors": 0}
    metrics = compute_anchor_acceptance_proxy(overlaps)
    return {
        "s_tau": metrics.s_tau,
        "mean_tvd": sum(tvds) / len(tvds),
        "num_anchors": len(overlaps),
    }


def _evaluate_probe_weights(  # noqa: PLR0913 - explicit GPU evaluation inputs
    eval_examples: Sequence[_AnchorExample],
    *,
    proj_in: object,
    proj_out: object,
    hidden_size: int,
    config: ProbeConfig,
    frozen_tensors: Mapping[str, object],
    device: str,
    long_context_threshold: int,
    torch_mod: object,
) -> dict[str, Any]:
    """Evaluate a trained probe on validation anchors, families, and <=2048 vs >2048 buckets."""
    torch = cast("Any", torch_mod)
    proj_in_fn = cast("Any", proj_in)
    proj_out_fn = cast("Any", proj_out)
    functional = torch.nn.functional
    embed_weight = frozen_tensors["model.language_model.embed_tokens.weight"]
    norm_weight = frozen_tensors["model.language_model.norm.weight"]
    lm_head_weight = cast("Any", frozen_tensors["lm_head.weight"])

    all_overlaps: list[tuple[float, ...]] = []
    all_tvds: list[float] = []
    family_overlaps: dict[str, list[tuple[float, ...]]] = {}
    family_tvds: dict[str, list[float]] = {}
    short_overlaps: list[tuple[float, ...]] = []
    short_tvds: list[float] = []
    long_overlaps: list[tuple[float, ...]] = []
    long_tvds: list[float] = []

    with torch.no_grad():
        for start in range(0, len(eval_examples), config.chunk_size_anchors):
            chunk = eval_examples[start : start + config.chunk_size_anchors]
            feats, anchor_embeds, teacher_h = _collate_anchor_chunk(
                chunk, embed_weight, device, torch_mod
            )
            teacher_normed = _apply_rmsnorm(teacher_h, norm_weight, torch_mod)
            teacher_logits = functional.linear(teacher_normed, lm_head_weight)
            teacher_probs = functional.softmax(teacher_logits.float(), dim=-1)

            probe_input = torch.cat([feats.float(), anchor_embeds.float()], dim=-1)
            pred_hidden = proj_out_fn(functional.silu(proj_in_fn(probe_input))).reshape(
                len(chunk), config.horizons, hidden_size
            )
            pred_normed = _apply_rmsnorm(pred_hidden, norm_weight, torch_mod)
            draft_logits = functional.linear(pred_normed, lm_head_weight)
            draft_probs = functional.softmax(draft_logits.float(), dim=-1)
            tv_tensor = 0.5 * (teacher_probs - draft_probs).abs().sum(dim=-1)
            tv_rows = tv_tensor.detach().cpu().tolist()

            for example, tv_row in zip(chunk, tv_rows, strict=True):
                overlaps = tuple(max(0.0, min(1.0, 1.0 - float(v))) for v in tv_row)
                mean_tv = sum(float(v) for v in tv_row) / len(tv_row)
                all_overlaps.append(overlaps)
                all_tvds.append(mean_tv)
                family_overlaps.setdefault(example.family, []).append(overlaps)
                family_tvds.setdefault(example.family, []).append(mean_tv)
                if example.anchor_pos <= long_context_threshold:
                    short_overlaps.append(overlaps)
                    short_tvds.append(mean_tv)
                else:
                    long_overlaps.append(overlaps)
                    long_tvds.append(mean_tv)

    overall = compute_anchor_acceptance_proxy(all_overlaps)
    return {
        "s_tau": overall.s_tau,
        "mean_tvd": sum(all_tvds) / len(all_tvds),
        "family_scores": {
            fam: compute_anchor_acceptance_proxy(rows).s_tau
            for fam, rows in sorted(family_overlaps.items())
        },
        "family_tvd": {fam: sum(vals) / len(vals) for fam, vals in sorted(family_tvds.items())},
        "length_buckets": {
            "le_2048": _summarize_bucket(short_overlaps, short_tvds),
            "gt_2048": _summarize_bucket(long_overlaps, long_tvds),
        },
        "num_eval_anchors": len(all_overlaps),
    }


def _execute_stage2_probe_fit(  # noqa: PLR0913 - remote GPU worker configuration surface
    *,
    cache_dir: str,
    slot_specs: list[dict[str, Any]],
    seed: int = 42,
    run_id: str = "stage2_probe_fit",
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    bottleneck_rank: int = 256,
    horizons: int = 8,
    chunk_size_anchors: int = 64,
    train_steps: int = 200,
    learning_rate: float = 1e-3,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    long_context_threshold: int = DEFAULT_LONG_CONTEXT_THRESHOLD,
) -> dict[str, Any]:
    """GPU-only Stage 2 worker fitting one anchor-conditioned bottleneck probe."""
    started = time.monotonic()
    config = ProbeConfig(
        bottleneck_rank=bottleneck_rank,
        horizons=horizons,
        chunk_size_anchors=chunk_size_anchors,
        seeds=(seed,),
    )
    slots = deserialize_slots(slot_specs)
    subset_id = format_subset_id(slots)
    feature_set = FeatureSet(name=subset_id, slots=slots)

    torch_mod = importlib.import_module("torch")
    cuda_available = bool(torch_mod.cuda.is_available())
    device = "cuda" if cuda_available else "cpu"
    if cuda_available:
        torch_mod.cuda.reset_peak_memory_stats()

    model_dir = Path(model_path)
    frozen_tensors = load_frozen_target_tensors(
        model_dir,
        model_dir / "model.safetensors.index.json",
        framework="pt",
        device=device,
    )
    hidden_size = int(frozen_tensors["model.language_model.norm.weight"].shape[0])
    feature_dim = feature_set.total_width_units * hidden_size
    param_count = estimate_probe_params(
        feature_dim=feature_dim,
        bottleneck_rank=config.bottleneck_rank,
        horizons=config.horizons,
    )

    train_examples, eval_examples = _stream_split_anchor_examples(
        Path(cache_dir),
        feature_set,
        hidden_size=hidden_size,
        horizons=config.horizons,
        max_train_samples=max_train_samples,
        max_eval_samples=max_eval_samples,
        torch_mod=torch_mod,
    )
    if not train_examples or not eval_examples:
        message = (
            f"Insufficient aligned anchors for {subset_id}: "
            f"train={len(train_examples)}, eval={len(eval_examples)}."
        )
        raise ValueError(message)

    proj_in, proj_out = _train_probe_weights(
        train_examples,
        feature_dim=feature_dim,
        hidden_size=hidden_size,
        config=config,
        seed=seed,
        train_steps=train_steps,
        learning_rate=learning_rate,
        frozen_tensors=frozen_tensors,
        device=device,
        torch_mod=torch_mod,
    )
    eval_metrics = _evaluate_probe_weights(
        eval_examples,
        proj_in=proj_in,
        proj_out=proj_out,
        hidden_size=hidden_size,
        config=config,
        frozen_tensors=frozen_tensors,
        device=device,
        long_context_threshold=long_context_threshold,
        torch_mod=torch_mod,
    )

    peak_vram_gib = (
        float(torch_mod.cuda.max_memory_allocated()) / _BYTES_PER_GIB if cuda_available else 0.0
    )
    elapsed_seconds = time.monotonic() - started
    receipt = build_run_receipt("stage_2", run_id, elapsed_seconds)
    return {
        "receipt": asdict(receipt),
        "subset_id": subset_id,
        "slots": [serialize_slot(slot) for slot in slots],
        "seed": seed,
        "s_tau": eval_metrics["s_tau"],
        "mean_tvd": eval_metrics["mean_tvd"],
        "family_scores": eval_metrics["family_scores"],
        "family_tvd": eval_metrics["family_tvd"],
        "length_buckets": eval_metrics["length_buckets"],
        "param_count": param_count,
        "hidden_size": hidden_size,
        "elapsed_seconds": elapsed_seconds,
        "peak_vram_gib": peak_vram_gib,
        "num_train_anchors": len(train_examples),
        "num_eval_anchors": eval_metrics["num_eval_anchors"],
    }


def _execute_stage2_preflight(  # noqa: PLR0913 - remote GPU worker configuration surface
    *,
    cache_dir: str = DEFAULT_CACHE_DIR,
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    run_id: str = "stage2_preflight",
    seed: int = 42,
    bottleneck_rank: int = 256,
    horizons: int = 8,
    chunk_size_anchors: int = 64,
    train_steps: int = 50,
    learning_rate: float = 1e-3,
    long_context_threshold: int = DEFAULT_LONG_CONTEXT_THRESHOLD,
) -> dict[str, Any]:
    """GPU-only Gate 2 preflight worker validating single-fit VRAM and latency."""
    preflight_slot = serialize_slot(FeatureSlot(44, "raw_mean"))
    result = _execute_stage2_probe_fit(
        cache_dir=cache_dir,
        slot_specs=[preflight_slot],
        seed=seed,
        run_id=run_id,
        model_path=model_path,
        bottleneck_rank=bottleneck_rank,
        horizons=horizons,
        chunk_size_anchors=chunk_size_anchors,
        train_steps=train_steps,
        learning_rate=learning_rate,
        long_context_threshold=long_context_threshold,
    )
    result["preflight"] = True
    result["frozen_tensor_keys"] = list(FROZEN_TARGET_TENSOR_KEYS)
    return result


def _merge_length_buckets(per_seed_payloads: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Average ``le_2048`` and ``gt_2048`` bucket metrics across finalist seeds."""
    merged: dict[str, Any] = {}
    for bucket in ("le_2048", "gt_2048"):
        valid = [
            payload["length_buckets"][bucket]
            for payload in per_seed_payloads
            if payload.get("length_buckets", {}).get(bucket, {}).get("s_tau") is not None
        ]
        if not valid:
            merged[bucket] = {"s_tau": None, "mean_tvd": None, "num_anchors": 0}
        else:
            merged[bucket] = {
                "s_tau": sum(float(item["s_tau"]) for item in valid) / len(valid),
                "mean_tvd": sum(float(item["mean_tvd"]) for item in valid) / len(valid),
                "num_anchors": int(valid[0]["num_anchors"]),
            }
    return merged


def _build_elsi_payload(single_slot_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute non-gating ELSI diagnostics across all ``raw_mean`` single-slot scores."""
    s_tau_by_decoder: dict[int, float] = {}
    tvd_by_decoder: dict[int, float] = {}
    for record in single_slot_records:
        if record["stream_mode"] == "raw_mean":
            decoder_index = int(record["decoder_index"])
            s_tau_by_decoder[decoder_index] = float(record["s_tau"])
            tvd_by_decoder[decoder_index] = float(record["mean_tvd"])
    if not s_tau_by_decoder:
        return {
            "s_tau_by_decoder": {},
            "elsi_s_tau": {},
            "tvd_by_decoder": {},
            "elsi_tvd": {},
        }
    elsi_s_tau = compute_elsi_diagnostic(s_tau_by_decoder, higher_is_better=True)
    elsi_tvd = compute_elsi_diagnostic(tvd_by_decoder, higher_is_better=False)
    return {
        "s_tau_by_decoder": {str(k): v for k, v in sorted(s_tau_by_decoder.items())},
        "elsi_s_tau": {str(k): v for k, v in sorted(elsi_s_tau.items())},
        "tvd_by_decoder": {str(k): v for k, v in sorted(tvd_by_decoder.items())},
        "elsi_tvd": {str(k): v for k, v in sorted(elsi_tvd.items())},
    }


def _dispatch_probe_wave(
    ledger: BudgetLedger,
    *,
    run_specs: Sequence[tuple[str, float]],
    kwargs_by_run_id: Mapping[str, dict[str, Any]],
    parallel_workers: int,
) -> list[dict[str, Any]]:
    """Reserve and dispatch Stage 2 probe fits in bounded sub-waves under ``BudgetLedger``."""
    results_by_id: dict[str, dict[str, Any]] = {}

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        payload = _invoke_remote(
            _remote_stage2_probe_fit,
            timeout_s,
            kwargs_by_run_id[dispatched_id],
        )
        results_by_id[dispatched_id] = payload
        return _receipt_from_payload(payload)

    sub_wave_size = max(1, parallel_workers * 2)
    for start in range(0, len(run_specs), sub_wave_size):
        sub_specs = run_specs[start : start + sub_wave_size]
        execute_budgeted_wave(
            ledger,
            "stage_2",
            sub_specs,
            _dispatch,
            max_workers=parallel_workers,
        )
    return [results_by_id[run_id] for run_id, _ in run_specs]


def run_stage2_preflight(  # noqa: PLR0913, PLR0917 - Modal CLI local entrypoint flags
    budget_file: str = DEFAULT_BUDGET_FILE,
    gates_file: str = DEFAULT_GATES_FILE,
    out_dir: str | None = None,
    cache_dir: str = DEFAULT_CACHE_DIR,
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    run_id: str = "stage2_preflight",
    estimated_usd: float = 2.0,
    seed: int = 42,
    bottleneck_rank: int = 256,
    horizons: int = 8,
    chunk_size_anchors: int = 64,
    train_steps: int = 50,
    learning_rate: float = 1e-3,
) -> dict[str, Any]:
    """Local controller: verify Gate 1, run Gate 2 preflight on 1xH100, and record Gate 2."""
    gate_ledger = GateLedger(Path(gates_file))
    gate_ledger.assert_prerequisite_passed("gate_2_probe_preflight")

    budget_ledger = BudgetLedger(Path(budget_file), experiment_id=DEFAULT_EXPERIMENT_ID)
    result_box: dict[str, dict[str, Any]] = {}

    def _dispatch(dispatched_id: str, timeout_s: int) -> RunReceipt:
        payload = _invoke_remote(
            _remote_stage2_preflight,
            timeout_s,
            {
                "cache_dir": cache_dir,
                "model_path": model_path,
                "run_id": dispatched_id,
                "seed": seed,
                "bottleneck_rank": bottleneck_rank,
                "horizons": horizons,
                "chunk_size_anchors": chunk_size_anchors,
                "train_steps": train_steps,
                "learning_rate": learning_rate,
            },
        )
        result_box[dispatched_id] = payload
        return _receipt_from_payload(payload)

    execute_budgeted_wave(budget_ledger, "stage_2", [(run_id, estimated_usd)], _dispatch)
    result = result_box[run_id]
    target_out_dir = Path(out_dir) if out_dir is not None else Path(budget_file).parent
    _atomic_write_json(target_out_dir / "gate2_preflight.json", result)
    gate_ledger.record_pass(
        "gate_2_probe_preflight",
        evidence=(
            f"peak_vram_gib={result['peak_vram_gib']:.3f} "
            f"elapsed_seconds={result['elapsed_seconds']:.2f} "
            f"s_tau={result['s_tau']:.4f}"
        ),
    )
    return result


def run_stage2_greedy_screen(  # noqa: PLR0913, PLR0917 - Modal CLI local entrypoint flags
    parallel_workers: int = 6,
    budget_file: str = DEFAULT_BUDGET_FILE,
    gates_file: str = DEFAULT_GATES_FILE,
    out_dir: str = DEFAULT_OUT_DIR,
    cache_dir: str = DEFAULT_CACHE_DIR,
    model_path: str = DEFAULT_TARGET_MODEL_PATH,
    run_prefix: str = "stage2",
    estimated_usd_per_fit: float = 1.5,
    screen_seed: int = 42,
    finalist_seeds: str = DEFAULT_FINALIST_SEEDS,
    bottleneck_rank: int = 256,
    horizons: int = 8,
    chunk_size_anchors: int = 64,
    train_steps: int = 200,
    learning_rate: float = 1e-3,
    max_width_units: int = 5,
    min_width_units: int = 3,
    min_lcb_gain: float = 0.01,
    enable_one_for_one_swap: bool = True,  # noqa: FBT001, FBT002 - Modal CLI flag
) -> dict[str, Any]:
    """Local controller: run parallel greedy Stage 2 screening and 3-seed finalist confirmation."""
    if parallel_workers <= 0:
        message = f"parallel_workers must be positive, got {parallel_workers}."
        raise ValueError(message)
    seeds = _parse_seed_list(finalist_seeds)
    GateLedger(Path(gates_file)).assert_prerequisite_passed("gate_3a_single_arm_resume")

    budget_ledger = BudgetLedger(Path(budget_file), experiment_id=DEFAULT_EXPERIMENT_ID)
    candidates = build_stage2_candidate_slots(include_concat4=True)
    policy = GreedySelectionPolicy(
        max_width_units=max_width_units,
        min_width_units=min_width_units,
        min_lcb_gain=min_lcb_gain,
        enable_one_for_one_swap=enable_one_for_one_swap,
    )

    round_counter = 0
    single_slot_records: list[dict[str, Any]] = []

    def _batch_scorer(subsets: Sequence[tuple[FeatureSlot, ...]]) -> list[CandidateEval]:
        nonlocal round_counter
        round_counter += 1
        run_specs: list[tuple[str, float]] = []
        kwargs_by_run_id: dict[str, dict[str, Any]] = {}
        for idx, subset in enumerate(subsets):
            run_id = f"{run_prefix}_r{round_counter}_c{idx:03d}"
            run_specs.append((run_id, estimated_usd_per_fit))
            kwargs_by_run_id[run_id] = {
                "cache_dir": cache_dir,
                "slot_specs": [serialize_slot(slot) for slot in subset],
                "seed": screen_seed,
                "run_id": run_id,
                "model_path": model_path,
                "bottleneck_rank": bottleneck_rank,
                "horizons": horizons,
                "chunk_size_anchors": chunk_size_anchors,
                "train_steps": train_steps,
                "learning_rate": learning_rate,
            }
        payloads = _dispatch_probe_wave(
            budget_ledger,
            run_specs=run_specs,
            kwargs_by_run_id=kwargs_by_run_id,
            parallel_workers=parallel_workers,
        )
        if round_counter == 1:
            for subset, payload in zip(subsets, payloads, strict=True):
                slot = subset[0]
                single_slot_records.append(
                    {
                        **serialize_slot(slot),
                        "s_tau": float(payload["s_tau"]),
                        "mean_tvd": float(payload["mean_tvd"]),
                        "length_buckets": payload["length_buckets"],
                        "family_scores": payload["family_scores"],
                    }
                )
        return [
            CandidateEval(
                s_tau=float(payload["s_tau"]),
                family_scores={str(k): float(v) for k, v in payload["family_scores"].items()},
            )
            for payload in payloads
        ]

    selection = run_greedy_feature_selection(candidates, _batch_scorer, policy=policy)

    finalist_run_specs: list[tuple[str, float]] = []
    finalist_kwargs: dict[str, dict[str, Any]] = {}
    selected_slot_specs = [serialize_slot(slot) for slot in selection.selected_slots]
    for seed_value in seeds:
        run_id = f"{run_prefix}_finalist_seed{seed_value}"
        finalist_run_specs.append((run_id, estimated_usd_per_fit))
        finalist_kwargs[run_id] = {
            "cache_dir": cache_dir,
            "slot_specs": selected_slot_specs,
            "seed": seed_value,
            "run_id": run_id,
            "model_path": model_path,
            "bottleneck_rank": bottleneck_rank,
            "horizons": horizons,
            "chunk_size_anchors": chunk_size_anchors,
            "train_steps": train_steps,
            "learning_rate": learning_rate,
        }
    finalist_payloads = _dispatch_probe_wave(
        budget_ledger,
        run_specs=finalist_run_specs,
        kwargs_by_run_id=finalist_kwargs,
        parallel_workers=parallel_workers,
    )
    finalist_mean_s_tau = sum(float(p["s_tau"]) for p in finalist_payloads) / len(finalist_payloads)
    finalist_mean_tvd = sum(float(p["mean_tvd"]) for p in finalist_payloads) / len(
        finalist_payloads
    )
    finalist_length_buckets = _merge_length_buckets(finalist_payloads)

    sorted_rankings = sorted(
        single_slot_records,
        key=lambda item: float(item["s_tau"]),
        reverse=True,
    )
    rankings_payload: dict[str, Any] = {
        "single_slot_rankings": sorted_rankings,
        "elsi_diagnostic": _build_elsi_payload(single_slot_records),
        "greedy_trace": {
            "selected_slots": selected_slot_specs,
            "total_width_units": selection.total_width_units,
            "rounds_completed": selection.rounds_completed,
            "swap_applied": selection.swap_applied,
            "lcb_gains_by_round": list(selection.lcb_gains_by_round),
        },
        "finalist_confirmation": {
            "seeds": list(seeds),
            "mean_s_tau": finalist_mean_s_tau,
            "mean_tvd": finalist_mean_tvd,
            "length_buckets": finalist_length_buckets,
            "per_seed": finalist_payloads,
        },
        "budget_summary": budget_ledger.summary().to_dict(),
    }
    candidate_c_payload: dict[str, Any] = {
        "name": "C",
        "total_width_units": selection.total_width_units,
        "slots": selected_slot_specs,
        "finalist_mean_s_tau": finalist_mean_s_tau,
        "finalist_mean_tvd": finalist_mean_tvd,
        "finalist_seeds": list(seeds),
        "rounds_completed": selection.rounds_completed,
        "swap_applied": selection.swap_applied,
    }

    output_root = Path(out_dir)
    _atomic_write_json(output_root / "stage2_probe_rankings.json", rankings_payload)
    _atomic_write_json(output_root / "candidate_c.json", candidate_c_payload)
    return {
        "rankings_path": str(output_root / "stage2_probe_rankings.json"),
        "candidate_c_path": str(output_root / "candidate_c.json"),
        "candidate_c": candidate_c_payload,
        "rankings": rankings_payload,
    }


_MODAL = _try_import_modal()
_EXPERIMENT_VOLUME: Any | None = None
app: Any | None = None
_remote_stage2_preflight: Any
_remote_stage2_probe_fit: Any

if _MODAL is not None:
    app = _MODAL.App(APP_NAME)
    _IMAGE = build_modal_image()
    _EXPERIMENT_VOLUME = get_experiment_volume()
    _VOLUMES = {
        WEIGHTS_MOUNT_PATH: get_weights_volume(),
        EXPERIMENT_MOUNT_PATH: _EXPERIMENT_VOLUME,
    }
    _remote_stage2_preflight = app.function(
        image=_IMAGE,
        gpu=modal_gpu_spec("stage_2"),
        volumes=_VOLUMES,
        timeout=3600,
    )(_execute_stage2_preflight)
    _remote_stage2_probe_fit = app.function(
        image=_IMAGE,
        gpu=modal_gpu_spec("stage_2"),
        volumes=_VOLUMES,
        timeout=3600,
    )(_execute_stage2_probe_fit)
    run_stage2_preflight = app.local_entrypoint(name="run_stage2_preflight")(run_stage2_preflight)
    run_stage2_greedy_screen = app.local_entrypoint(name="run_stage2_greedy_screen")(
        run_stage2_greedy_screen
    )
else:
    _remote_stage2_preflight = _execute_stage2_preflight
    _remote_stage2_probe_fit = _execute_stage2_probe_fit


__all__ = [
    "APP_NAME",
    "DEFAULT_BUDGET_FILE",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_FINALIST_SEEDS",
    "DEFAULT_GATES_FILE",
    "DEFAULT_LONG_CONTEXT_THRESHOLD",
    "DEFAULT_OUT_DIR",
    "app",
    "build_stage2_candidate_slots",
    "deserialize_slots",
    "format_subset_id",
    "run_stage2_greedy_screen",
    "run_stage2_preflight",
    "serialize_slot",
]
