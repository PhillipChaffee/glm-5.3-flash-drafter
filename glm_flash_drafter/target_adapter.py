"""GLM-5.3-Flash target adapter: DSA alias fix, raw B45 hooks, parity, and selective loader."""

import importlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self, SupportsFloat, cast

from glm_flash_drafter.features import (
    HC_MULT,
    HIDDEN_SIZE,
    NUM_DECODER_LAYERS,
    CapturePoolPlan,
)

DSA_ALIAS_FROM = "deepseek_sparse_attention"
DSA_ALIAS_TO = "indexed_attention"

FROZEN_TARGET_TENSOR_KEYS: tuple[str, ...] = (
    "lm_head.weight",
    "model.language_model.embed_tokens.weight",
    "model.language_model.norm.weight",
)

_EXPECTED_STREAM_RANK = 4
_STREAM_DIM = 2


class TensorLike(Protocol):
    """Minimal tensor protocol for shape and dtype inspection."""

    @property
    def shape(self) -> Sequence[int]:
        """Return tensor dimensions."""

    @property
    def dtype(self) -> object:
        """Return tensor dtype object or name."""


class ParityTensor(TensorLike, Protocol):
    """Tensor protocol supporting subtraction, absolute value, and scalar max reduction."""

    def __sub__(self, other: Self, /) -> Self:
        """Return elementwise difference."""

    def __abs__(self) -> Self:
        """Return elementwise absolute value."""

    def max(self) -> SupportsFloat:
        """Return maximum scalar element."""


class HookHandle(Protocol):
    """Removable forward-hook handle returned by a decoder layer."""

    def remove(self) -> None:
        """Detach this hook from its decoder layer."""


class DecoderLayer(Protocol):
    """Decoder layer exposing PyTorch-style forward-hook registration."""

    def register_forward_hook(
        self,
        hook: Callable[[object, object, object], object],
    ) -> HookHandle:
        """Register a forward hook and return its removable handle."""


class LanguageModel(Protocol):
    """Target language model exposing indexed decoder layers."""

    @property
    def layers(self) -> Sequence[DecoderLayer]:
        """Return ordered decoder layers."""


@dataclass(frozen=True)
class ParityReport:
    """Result of comparing reconstructed raw-B45 output against target last_hidden_state.

    Attributes:
        matched: True when `max_abs_diff <= atol`.
        max_abs_diff: Maximum elementwise absolute difference across the compared tensors.
        dtype_name: Normalized dtype string of the reconstructed tensor (without `torch.` prefix).
    """

    matched: bool
    max_abs_diff: float
    dtype_name: str


def normalize_glm5_layer_types(layer_types: Sequence[str]) -> list[str]:
    """Return a new layer-type list with Hub DSA aliases mapped to Transformers' key.

    Args:
        layer_types: Ordered per-layer attention type names from a GLM-5.3-Flash config.

    Returns:
        New list with every `deepseek_sparse_attention` entry replaced by `indexed_attention`.
    """
    return [
        DSA_ALIAS_TO if layer_type == DSA_ALIAS_FROM else layer_type for layer_type in layer_types
    ]


def resolve_frozen_tensor_shards(shard_index_path: Path) -> dict[str, str]:
    """Resolve checkpoint shard filenames for the three frozen target tensors.

    Args:
        shard_index_path: Path to `model.safetensors.index.json`.

    Returns:
        Mapping from each key in `FROZEN_TARGET_TENSOR_KEYS` to its safetensors shard filename.
    """
    payload = json.loads(shard_index_path.read_text(encoding="utf-8"))
    weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
    if not isinstance(weight_map, dict):
        message = f"Expected object 'weight_map' in {shard_index_path}."
        raise TypeError(message)

    resolved: dict[str, str] = {}
    for key in FROZEN_TARGET_TENSOR_KEYS:
        if key not in weight_map:
            message = f"Missing required frozen target tensor key {key!r} in {shard_index_path}."
            raise KeyError(message)
        shard_name = weight_map[key]
        if not isinstance(shard_name, str) or not shard_name:
            message = f"Expected non-empty shard filename for key {key!r} in {shard_index_path}."
            raise ValueError(message)
        resolved[key] = shard_name
    return resolved


def _unpack_layer_output(output: object) -> TensorLike:
    candidate = output[0] if isinstance(output, tuple) else output
    return cast("TensorLike", candidate)


def _validate_four_stream_tensor(
    tensor: TensorLike,
    *,
    label: str,
    expected_hidden_size: int | None,
) -> None:
    shape = tuple(tensor.shape)
    if len(shape) != _EXPECTED_STREAM_RANK or shape[_STREAM_DIM] != HC_MULT:
        message = (
            f"Expected 4-stream tensor of shape (B, T, {HC_MULT}, H) for {label}, "
            f"got shape {shape}."
        )
        raise ValueError(message)
    if expected_hidden_size is not None and shape[3] != expected_hidden_size:
        message = f"Expected hidden size {expected_hidden_size} for {label}, got {shape[3]}."
        raise ValueError(message)


def _reduce_stream_mean[T](tensor: T) -> T:
    mean_method: Callable[..., T] = tensor.mean  # type: ignore[attr-defined]
    try:
        return mean_method(dim=_STREAM_DIM)
    except TypeError:
        return mean_method(axis=_STREAM_DIM)


def _dtype_name(tensor: TensorLike) -> str:
    return str(tensor.dtype).removeprefix("torch.")


class RawBlockCaptureSession:
    """Context manager capturing raw 4-stream decoder outputs directly from target layers.

    Hooks `language_model.layers[i]` directly so the final boundary (`B45`, decoder 44)
    is captured before the target's hyper-head stream mean and final RMSNorm.
    """

    def __init__(
        self,
        language_model: LanguageModel,
        plan: CapturePoolPlan,
        *,
        expected_hidden_size: int | None = HIDDEN_SIZE,
        offload_to_cpu: bool = False,
    ) -> None:
        """Initialize capture buffers and validate target layer count.

        Args:
            language_model: Target language model exposing `.layers`.
            plan: Capture pool plan naming full-stream, mean-only, and teacher decoders.
            expected_hidden_size: Required trailing hidden dimension, or None to skip width checks.
            offload_to_cpu: When True, detach and copy captured tensors to CPU inside hooks.
        """
        if len(language_model.layers) < NUM_DECODER_LAYERS:
            message = (
                f"Expected at least {NUM_DECODER_LAYERS} decoder layers, "
                f"got {len(language_model.layers)}."
            )
            raise ValueError(message)
        self._language_model = language_model
        self.plan = plan
        self._expected_hidden_size = expected_hidden_size
        self._offload_to_cpu = offload_to_cpu
        self._full_set = frozenset(plan.full_stream_decoders)
        self._mean_set = frozenset(plan.mean_only_decoders)
        self._hook_decoder_indices = tuple(
            dict.fromkeys(
                (*plan.full_stream_decoders, *plan.mean_only_decoders, plan.teacher_decoder)
            )
        )
        self._handles: list[HookHandle] = []
        self.captured_full_streams: dict[int, TensorLike] = {}
        self.captured_mean_streams: dict[int, TensorLike] = {}
        self.teacher_m45: TensorLike | None = None

    def _maybe_offload(self, tensor: TensorLike) -> TensorLike:
        if not self._offload_to_cpu:
            return tensor
        detach_fn = getattr(tensor, "detach", None)
        detached = detach_fn() if callable(detach_fn) else tensor
        cpu_fn = getattr(detached, "cpu", None)
        return cast("TensorLike", cpu_fn()) if callable(cpu_fn) else cast("TensorLike", detached)

    def _make_hook(self, decoder_index: int) -> Callable[[object, object, object], None]:
        def _hook(_module: object, _inputs: object, output: object) -> None:
            raw_tensor = _unpack_layer_output(output)
            _validate_four_stream_tensor(
                raw_tensor,
                label=f"decoder {decoder_index}",
                expected_hidden_size=self._expected_hidden_size,
            )
            if decoder_index in self._full_set:
                self.captured_full_streams[decoder_index] = self._maybe_offload(raw_tensor)
            if decoder_index in self._mean_set:
                self.captured_mean_streams[decoder_index] = self._maybe_offload(
                    _reduce_stream_mean(raw_tensor)
                )
            if decoder_index == self.plan.teacher_decoder:
                self.teacher_m45 = self._maybe_offload(_reduce_stream_mean(raw_tensor))

        return _hook

    def _remove_hooks(self) -> None:
        while self._handles:
            self._handles.pop().remove()

    def __enter__(self) -> Self:
        """Clear prior captures and register forward hooks for every planned decoder."""
        self._remove_hooks()
        self.captured_full_streams.clear()
        self.captured_mean_streams.clear()
        self.teacher_m45 = None
        try:
            for decoder_index in self._hook_decoder_indices:
                handle = self._language_model.layers[decoder_index].register_forward_hook(
                    self._make_hook(decoder_index)
                )
                self._handles.append(handle)
        except BaseException:
            self._remove_hooks()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Detach every registered forward hook."""
        self._remove_hooks()


def verify_final_boundary_parity[T: ParityTensor](
    raw_b45: T,
    last_hidden_state: T,
    final_norm_fn: Callable[[T], T],
    atol: float = 0.0,
) -> ParityReport:
    """Verify that mean(raw_b45, dim=2) through final_norm_fn matches last_hidden_state.

    Args:
        raw_b45: Captured 4-stream output hidden state from decoder 44, shaped `(B, T, 4, H)`.
        last_hidden_state: Target model's final normalized output hidden state, shaped `(B, T, H)`.
        final_norm_fn: Callable applying the target model's final RMSNorm.
        atol: Maximum permitted absolute elementwise difference.

    Returns:
        ParityReport recording whether the tensors matched, max absolute diff, and dtype name.
    """
    if atol < 0.0:
        message = f"atol must be non-negative, got {atol}."
        raise ValueError(message)
    _validate_four_stream_tensor(raw_b45, label="raw_b45", expected_hidden_size=None)
    reconstructed = final_norm_fn(_reduce_stream_mean(raw_b45))
    raw_dtype = _dtype_name(raw_b45)
    reconstructed_dtype = _dtype_name(reconstructed)
    target_dtype = _dtype_name(last_hidden_state)
    if reconstructed_dtype != raw_dtype or reconstructed_dtype != target_dtype:
        message = (
            f"Final boundary dtype mismatch: raw_b45={raw_dtype}, "
            f"reconstructed={reconstructed_dtype}, last_hidden_state={target_dtype}."
        )
        raise ValueError(message)
    if tuple(reconstructed.shape) != tuple(last_hidden_state.shape):
        message = (
            f"Final boundary shape mismatch: reconstructed {tuple(reconstructed.shape)} "
            f"vs last_hidden_state {tuple(last_hidden_state.shape)}."
        )
        raise ValueError(message)
    max_abs_diff = float(abs(reconstructed - last_hidden_state).max())
    return ParityReport(
        matched=max_abs_diff <= atol,
        max_abs_diff=max_abs_diff,
        dtype_name=reconstructed_dtype,
    )


def load_frozen_target_tensors(
    model_dir: Path,
    shard_index_path: Path,
    *,
    framework: str = "pt",
    device: str = "cpu",
) -> dict[str, Any]:
    """Selectively load only the three frozen target tensors from their safetensors shards.

    Lazily imports `safetensors.safe_open` at call time so CPU-only test environments do not
    require `safetensors` or `torch` when importing this module.

    Args:
        model_dir: Directory containing the checkpoint `.safetensors` shard files.
        shard_index_path: Path to `model.safetensors.index.json`.
        framework: Target tensor framework passed to `safetensors.safe_open`.
        device: Target device passed to `safetensors.safe_open`.

    Returns:
        Mapping from each key in `FROZEN_TARGET_TENSOR_KEYS` to its loaded tensor.
    """
    shard_by_key = resolve_frozen_tensor_shards(shard_index_path)
    keys_by_shard: dict[str, list[str]] = {}
    for key, shard_name in shard_by_key.items():
        keys_by_shard.setdefault(shard_name, []).append(key)

    safetensors = importlib.import_module("safetensors")
    loaded: dict[str, Any] = {}
    for shard_name, keys in keys_by_shard.items():
        shard_path = model_dir / shard_name
        if not shard_path.is_file():
            message = f"Required safetensors shard not found: {shard_path}."
            raise FileNotFoundError(message)
        with safetensors.safe_open(shard_path, framework=framework, device=device) as handle:
            for key in keys:
                loaded[key] = handle.get_tensor(key)
    return loaded


__all__ = [
    "DSA_ALIAS_FROM",
    "DSA_ALIAS_TO",
    "FROZEN_TARGET_TENSOR_KEYS",
    "DecoderLayer",
    "HookHandle",
    "LanguageModel",
    "ParityReport",
    "ParityTensor",
    "RawBlockCaptureSession",
    "TensorLike",
    "load_frozen_target_tensors",
    "normalize_glm5_layer_types",
    "resolve_frozen_tensor_shards",
    "verify_final_boundary_parity",
]
