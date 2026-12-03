"""Stage 3 runtime bindings for model initialization and native or v3 training inputs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

from glm_flash_drafter.feature_cache import CachedSampleView, FeatureCacheReader
from glm_flash_drafter.features import HIDDEN_SIZE
from glm_flash_drafter.trainer import derive_feature_block_seed
from gpu.modal_workers.common import decode_sample_features, resolve_fast_read_plan
from gpu.modal_workers.native_capture import (
    NATIVE_CAPTURE_MANIFEST,
    NativeCaptureReader,
    NativeCaptureSample,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from types import ModuleType

    from glm_flash_drafter.features import FeatureSet

type TrainingSample = CachedSampleView | NativeCaptureSample
type TrainingReader = FeatureCacheReader | NativeCaptureReader


@dataclass(frozen=True)
class WorkerRuntime:
    """Active drafter, device, optional legacy feature projection and native data identity."""

    torch_mod: ModuleType
    drafter: object
    device: str
    read_feature_set: FeatureSet | None = None
    reduce_flags: tuple[bool, ...] = ()
    training_stream_sha256: str | None = None


def _tensor_sha256(torch_mod: ModuleType, tensor: object) -> str:
    t_mod = cast("Any", torch_mod)
    detached = cast("Any", tensor).detach().to(device="cpu", dtype=t_mod.float32).contiguous()
    return hashlib.sha256(bytes(detached.numpy().tobytes())).hexdigest()


def _derive_param_seed(param_name: str, base_seed: int) -> int:
    key = json.dumps([base_seed, "trunk", param_name], separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & ((1 << 63) - 1)


def _init_normal_seeded(torch_mod: ModuleType, param: object, seed: int) -> None:
    t, p = cast("Any", torch_mod), cast("Any", param)
    gen = t.Generator(device="cpu")
    gen.manual_seed(seed)
    buf = t.empty(tuple(p.shape), dtype=t.float32)
    buf.normal_(mean=0.0, std=0.02, generator=gen)
    p.copy_(buf.to(device=p.device, dtype=p.dtype))


def apply_matched_shared_init(
    runtime: WorkerRuntime, feature_set: FeatureSet, base_seed: int
) -> tuple[dict[str, str], dict[str, str]]:
    """Initialize shared parameters independently of the number of feature slots."""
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
                runtime.torch_mod, col_slice, derive_feature_block_seed(slot, base_seed=base_seed)
            )
            fc_hashes[slot.slot_id] = _tensor_sha256(runtime.torch_mod, col_slice)
            col += cols
    return trunk_hashes, fc_hashes


def decode_sample_tensors(
    runtime: WorkerRuntime, sample: TrainingSample, width_units: int
) -> tuple[object, object]:
    """Expose context and pre-RMSNorm teacher rows without padding native captures."""
    if isinstance(sample, NativeCaptureSample):
        states = sample.hidden_states.to(device=runtime.device)
        return states.flatten(1).unsqueeze(0), states[:, -1, :].unsqueeze(0)
    t, seq_len = cast("Any", runtime.torch_mod), len(sample.token_ids)
    if runtime.read_feature_set is not None and any(runtime.reduce_flags):
        decoded = cast(
            "Any",
            decode_sample_features(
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


def open_training_data(
    cache_dir: Path, feature_set: FeatureSet, runtime: WorkerRuntime
) -> tuple[TrainingReader, WorkerRuntime]:
    """Choose one sealed layout, shared by training and offline evaluation."""
    if (cache_dir / NATIVE_CAPTURE_MANIFEST).exists():
        if (cache_dir / "manifest.json").exists():
            message = "Ambiguous cache directory: contains both native and v3 manifests."
            raise ValueError(message)
        return NativeCaptureReader(cache_dir, feature_set), runtime
    read_set, flags = resolve_fast_read_plan(cache_dir, feature_set)
    return FeatureCacheReader(cache_dir, read_set), replace(
        runtime, read_feature_set=read_set, reduce_flags=flags
    )


def stream_split_samples(
    reader: TrainingReader, split: str, start_index: int = 0
) -> Iterator[tuple[int, TrainingSample]]:
    """Yield the selected split beginning at an inclusive global sample cursor."""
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
