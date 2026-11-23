import json
import math
import sys
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Self

import pytest

from glm_flash_drafter.features import (
    HC_MULT,
    HIDDEN_SIZE,
    NUM_DECODER_LAYERS,
    CapturePoolPlan,
    build_capture_pool_plan,
)
from glm_flash_drafter.target_adapter import (
    DSA_ALIAS_FROM,
    DSA_ALIAS_TO,
    FROZEN_TARGET_TENSOR_KEYS,
    ParityReport,
    RawBlockCaptureSession,
    load_frozen_target_tensors,
    normalize_glm5_layer_types,
    resolve_frozen_tensor_shards,
    verify_final_boundary_parity,
)


class TinyTensor:
    """Minimal duck-typed tensor supporting 4-stream mean reduction and parity arithmetic."""

    def __init__(
        self,
        values: Sequence[float],
        shape: tuple[int, ...],
        dtype: str = "bfloat16",
    ) -> None:
        if math.prod(shape) != len(values):
            raise ValueError(
                f"Expected {math.prod(shape)} values for shape {shape}, got {len(values)}"
            )
        self._values = [float(value) for value in values]
        self.shape = shape
        self.dtype = dtype

    def mean(self, *, dim: int | None = None, axis: int | None = None) -> "TinyTensor":
        target_dim = dim if dim is not None else axis
        if target_dim != 2 or len(self.shape) != 4:
            raise ValueError(
                f"TinyTensor.mean supports dim=2 on 4D tensors, "
                f"got dim={target_dim}, shape={self.shape}"
            )
        batch, seq_len, streams, hidden = self.shape
        reduced: list[float] = []
        for b in range(batch):
            for t in range(seq_len):
                for h in range(hidden):
                    total = 0.0
                    for s in range(streams):
                        idx = (((b * seq_len + t) * streams + s) * hidden) + h
                        total += self._values[idx]
                    reduced.append(total / streams)
        return TinyTensor(reduced, shape=(batch, seq_len, hidden), dtype=self.dtype)

    def scale(self, factor: float) -> "TinyTensor":
        return TinyTensor(
            [value * factor for value in self._values],
            shape=self.shape,
            dtype=self.dtype,
        )

    def __sub__(self, other: "TinyTensor") -> "TinyTensor":
        if self.shape != other.shape:
            raise ValueError(f"Shape mismatch: {self.shape} vs {other.shape}")
        diffs = [left - right for left, right in zip(self._values, other._values, strict=True)]
        return TinyTensor(diffs, shape=self.shape, dtype=self.dtype)

    def __abs__(self) -> "TinyTensor":
        return TinyTensor(
            [abs(value) for value in self._values],
            shape=self.shape,
            dtype=self.dtype,
        )

    def max(self) -> float:
        return max(self._values) if self._values else 0.0


class AxisOnlyTensor:
    """Duck-typed tensor whose mean method accepts only `axis`, like numpy arrays."""

    def __init__(self, shape: tuple[int, ...], dtype: str = "float32") -> None:
        self.shape = shape
        self.dtype = dtype

    def mean(self, *, axis: int) -> "AxisOnlyTensor":
        if axis != 2 or len(self.shape) != 4:
            raise ValueError(f"Unexpected axis={axis} for shape={self.shape}")
        batch, seq_len, _streams, hidden = self.shape
        return AxisOnlyTensor(shape=(batch, seq_len, hidden), dtype=self.dtype)


class ShapeOnlyTensor:
    """Lightweight tensor for shape-only hook tests with large hidden dimensions."""

    def __init__(self, shape: tuple[int, ...], dtype: str = "bfloat16") -> None:
        self.shape = shape
        self.dtype = dtype

    def mean(self, *, dim: int) -> "ShapeOnlyTensor":
        if dim != 2 or len(self.shape) != 4:
            raise ValueError(f"Unexpected dim={dim} for shape={self.shape}")
        batch, seq_len, _streams, hidden = self.shape
        return ShapeOnlyTensor(shape=(batch, seq_len, hidden), dtype=self.dtype)


type HookFn = Callable[[object, object, object], object]


class FakeHookHandle:
    """Removable forward hook handle matching PyTorch's RemovableHandle interface."""

    def __init__(self, hooks: list[HookFn], fn: HookFn) -> None:
        self._hooks = hooks
        self._fn = fn
        self.removed = False

    def remove(self) -> None:
        if not self.removed:
            self._hooks.remove(self._fn)
            self.removed = True


class FakeDecoderLayer:
    """Minimal decoder layer supporting PyTorch-style forward hooks."""

    def __init__(self) -> None:
        self.hooks: list[HookFn] = []

    def register_forward_hook(self, hook: HookFn) -> FakeHookHandle:
        self.hooks.append(hook)
        return FakeHookHandle(self.hooks, hook)

    def emit(self, output: object) -> None:
        for hook in list(self.hooks):
            hook(self, (), output)


class FakeLanguageModel:
    """Fake target language model exposing `.layers` and a test `emit()` helper."""

    def __init__(self, num_layers: int = NUM_DECODER_LAYERS) -> None:
        self.layers = [FakeDecoderLayer() for _ in range(num_layers)]

    def emit(
        self,
        layer_index: int,
        *,
        shape: tuple[int, ...] | None = None,
        tensor: object | None = None,
        wrap_tuple: bool = False,
        dtype: str = "bfloat16",
    ) -> object:
        payload = tensor if tensor is not None else ShapeOnlyTensor(shape=shape or (), dtype=dtype)
        output: object = (payload, "dummy_cache") if wrap_tuple else payload
        self.layers[layer_index].emit(output)
        return payload

    def total_active_hooks(self) -> int:
        return sum(len(layer.hooks) for layer in self.layers)


@pytest.fixture
def make_tiny_tensor() -> Callable[[Sequence[float], tuple[int, ...], str], TinyTensor]:
    def _factory(
        values: Sequence[float],
        shape: tuple[int, ...],
        dtype: str = "bfloat16",
    ) -> TinyTensor:
        return TinyTensor(values, shape=shape, dtype=dtype)

    return _factory


@pytest.fixture
def fake_language_model_45() -> FakeLanguageModel:
    return FakeLanguageModel(num_layers=NUM_DECODER_LAYERS)


def test_normalize_dsa_alias_and_resolve_pinned_frozen_shards() -> None:
    assert DSA_ALIAS_FROM == "deepseek_sparse_attention"
    assert DSA_ALIAS_TO == "indexed_attention"

    orig = ["linear_attention", "deepseek_sparse_attention"]
    assert normalize_glm5_layer_types(orig) == ["linear_attention", "indexed_attention"]
    assert orig[1] == "deepseek_sparse_attention"

    index_path = Path("reference/glm-5.3-flash/model.safetensors.index.json")
    shards = resolve_frozen_tensor_shards(index_path)
    assert shards == {
        "lm_head.weight": "model-00001-of-00062.safetensors",
        "model.language_model.embed_tokens.weight": "model-00001-of-00062.safetensors",
        "model.language_model.norm.weight": "model-00062-of-00062.safetensors",
    }
    assert tuple(sorted(shards)) == tuple(sorted(FROZEN_TARGET_TENSOR_KEYS))


def test_resolve_frozen_tensor_shards_validation(tmp_path: Path) -> None:
    bad_index = tmp_path / "bad.json"
    bad_index.write_text(json.dumps({"metadata": {}}), encoding="utf-8")
    with pytest.raises(TypeError, match="weight_map"):
        resolve_frozen_tensor_shards(bad_index)

    missing_key_index = tmp_path / "missing.json"
    missing_key_index.write_text(
        json.dumps({"weight_map": {"lm_head.weight": "shard-1.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(KeyError, match=r"embed_tokens\.weight"):
        resolve_frozen_tensor_shards(missing_key_index)

    empty_shard_index = tmp_path / "empty_shard.json"
    empty_shard_index.write_text(
        json.dumps(
            {
                "weight_map": {
                    "lm_head.weight": "",
                    "model.language_model.embed_tokens.weight": "shard-1.safetensors",
                    "model.language_model.norm.weight": "shard-2.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shard filename"):
        resolve_frozen_tensor_shards(empty_shard_index)


def test_capture_session_rejects_collapsed_final_tensor_and_checks_parity(
    fake_language_model_45: FakeLanguageModel,
    make_tiny_tensor: Callable[[Sequence[float], tuple[int, ...], str], TinyTensor],
) -> None:
    with RawBlockCaptureSession(
        fake_language_model_45,
        build_capture_pool_plan(full_stream_control=False),
    ) as session:
        with pytest.raises(ValueError, match="4-stream tensor"):
            fake_language_model_45.emit(44, shape=(1, 2, HIDDEN_SIZE))
        fake_language_model_45.emit(44, shape=(1, 2, HC_MULT, HIDDEN_SIZE))
        assert session.captured_full_streams[44].shape == (1, 2, HC_MULT, HIDDEN_SIZE)
        assert session.teacher_m45 is not None
        assert session.teacher_m45.shape == (1, 2, HIDDEN_SIZE)

    assert fake_language_model_45.total_active_hooks() == 0

    raw_b45 = make_tiny_tensor([2.0, 4.0] * 4, (1, 1, 4, 2), "bfloat16")
    last_hidden = make_tiny_tensor([4.0, 8.0], (1, 1, 2), "bfloat16")
    report = verify_final_boundary_parity(raw_b45, last_hidden, lambda t: t.scale(2.0), atol=0.0)
    assert report == ParityReport(matched=True, max_abs_diff=0.0, dtype_name="bfloat16")


def test_capture_session_handles_tuples_mean_only_teacher_only_and_cleanup(
    fake_language_model_45: FakeLanguageModel,
) -> None:
    plan = CapturePoolPlan(
        full_stream_decoders=(2, 43),
        mean_only_decoders=(19,),
        teacher_decoder=44,
    )
    with RawBlockCaptureSession(fake_language_model_45, plan) as session:
        assert fake_language_model_45.total_active_hooks() == 4
        fake_language_model_45.emit(2, shape=(1, 3, HC_MULT, HIDDEN_SIZE), wrap_tuple=True)
        fake_language_model_45.emit(
            19,
            tensor=AxisOnlyTensor(shape=(1, 3, HC_MULT, HIDDEN_SIZE), dtype="bfloat16"),
            wrap_tuple=True,
        )
        fake_language_model_45.emit(44, shape=(1, 3, HC_MULT, HIDDEN_SIZE))

        assert session.captured_full_streams[2].shape == (1, 3, HC_MULT, HIDDEN_SIZE)
        assert session.captured_mean_streams[19].shape == (1, 3, HIDDEN_SIZE)
        assert session.captured_mean_streams[19].dtype == "bfloat16"
        assert 44 not in session.captured_full_streams
        assert session.teacher_m45 is not None
        assert session.teacher_m45.shape == (1, 3, HIDDEN_SIZE)

    assert fake_language_model_45.total_active_hooks() == 0


def test_capture_session_validation_and_exception_cleanup(
    fake_language_model_45: FakeLanguageModel,
) -> None:
    short_model = FakeLanguageModel(num_layers=10)
    with pytest.raises(ValueError, match="45 decoder layers"):
        RawBlockCaptureSession(short_model, build_capture_pool_plan(full_stream_control=False))

    plan = CapturePoolPlan(full_stream_decoders=(44,), mean_only_decoders=(), teacher_decoder=44)
    with RawBlockCaptureSession(fake_language_model_45, plan):
        assert fake_language_model_45.total_active_hooks() == 1
        with pytest.raises(ValueError, match="4-stream tensor"):
            fake_language_model_45.emit(44, shape=(1, 2, 3, HIDDEN_SIZE))
        with pytest.raises(ValueError, match="hidden size"):
            fake_language_model_45.emit(44, shape=(1, 2, HC_MULT, 128))
    assert fake_language_model_45.total_active_hooks() == 0

    def _enter_and_fail() -> None:
        with RawBlockCaptureSession(fake_language_model_45, plan):
            assert fake_language_model_45.total_active_hooks() == 1
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _enter_and_fail()
    assert fake_language_model_45.total_active_hooks() == 0


def test_verify_final_boundary_parity_edge_cases(
    make_tiny_tensor: Callable[[Sequence[float], tuple[int, ...], str], TinyTensor],
) -> None:
    raw_b45 = make_tiny_tensor([2.0, 4.0] * 4, (1, 1, 4, 2), "torch.bfloat16")
    last_hidden = make_tiny_tensor([4.0, 8.25], (1, 1, 2), "torch.bfloat16")

    strict_report = verify_final_boundary_parity(
        raw_b45,
        last_hidden,
        lambda t: t.scale(2.0),
        atol=0.0,
    )
    assert strict_report.matched is False
    assert strict_report.max_abs_diff == pytest.approx(0.25)
    assert strict_report.dtype_name == "bfloat16"

    relaxed_report = verify_final_boundary_parity(
        raw_b45,
        last_hidden,
        lambda t: t.scale(2.0),
        atol=0.25,
    )
    assert relaxed_report.matched is True

    with pytest.raises(ValueError, match="4-stream tensor"):
        verify_final_boundary_parity(last_hidden, last_hidden, lambda t: t)

    with pytest.raises(ValueError, match="atol"):
        verify_final_boundary_parity(raw_b45, last_hidden, lambda t: t, atol=-1e-5)

    wrong_shape_hidden = make_tiny_tensor([4.0, 8.0, 12.0], (1, 1, 3), "bfloat16")
    with pytest.raises(ValueError, match="shape mismatch"):
        verify_final_boundary_parity(raw_b45, wrong_shape_hidden, lambda t: t)


def test_verify_final_boundary_parity_rejects_dtype_mismatch(
    make_tiny_tensor: Callable[[Sequence[float], tuple[int, ...], str], TinyTensor],
) -> None:
    raw_b45 = make_tiny_tensor([2.0, 4.0] * 4, (1, 1, 4, 2), "bfloat16")
    last_hidden_bf16 = make_tiny_tensor([2.0, 4.0], (1, 1, 2), "bfloat16")
    last_hidden_fp32 = make_tiny_tensor([2.0, 4.0], (1, 1, 2), "float32")

    def _promote_to_fp32(tensor: TinyTensor) -> TinyTensor:
        return TinyTensor(tensor._values, shape=tensor.shape, dtype="float32")

    with pytest.raises(ValueError, match="dtype mismatch"):
        verify_final_boundary_parity(raw_b45, last_hidden_bf16, _promote_to_fp32)

    with pytest.raises(ValueError, match="dtype mismatch"):
        verify_final_boundary_parity(raw_b45, last_hidden_fp32, lambda t: t)


def test_capture_session_clears_stale_state_on_reentry_and_rolls_back_partial_enter(
    fake_language_model_45: FakeLanguageModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = CapturePoolPlan(
        full_stream_decoders=(2,),
        mean_only_decoders=(19,),
        teacher_decoder=44,
    )
    session = RawBlockCaptureSession(fake_language_model_45, plan)

    with session:
        fake_language_model_45.emit(2, shape=(1, 2, HC_MULT, HIDDEN_SIZE))
        fake_language_model_45.emit(19, shape=(1, 2, HC_MULT, HIDDEN_SIZE))
        fake_language_model_45.emit(44, shape=(1, 2, HC_MULT, HIDDEN_SIZE))
        assert 2 in session.captured_full_streams
        assert 19 in session.captured_mean_streams
        assert session.teacher_m45 is not None

    with session as reentered:
        assert reentered.captured_full_streams == {}
        assert reentered.captured_mean_streams == {}
        assert reentered.teacher_m45 is None

    def _fail_register(_hook: HookFn) -> FakeHookHandle:
        raise RuntimeError("hook registration failed")

    monkeypatch.setattr(fake_language_model_45.layers[19], "register_forward_hook", _fail_register)

    def _enter_failing_session() -> None:
        with RawBlockCaptureSession(fake_language_model_45, plan):
            pass

    with pytest.raises(RuntimeError, match="hook registration failed"):
        _enter_failing_session()
    assert fake_language_model_45.total_active_hooks() == 0


def test_load_frozen_target_tensors_reads_only_resolved_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shard_1 = tmp_path / "model-00001-of-00062.safetensors"
    shard_62 = tmp_path / "model-00062-of-00062.safetensors"
    shard_1.write_bytes(b"stub-1")
    shard_62.write_bytes(b"stub-62")

    opened_calls: list[tuple[Path, str, str]] = []
    fetched_keys: list[tuple[str, str]] = []

    class FakeSafeOpen:
        def __init__(self, path: Path, *, framework: str, device: str) -> None:
            self._path = Path(path)
            opened_calls.append((self._path, framework, device))

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get_tensor(self, key: str) -> str:
            fetched_keys.append((self._path.name, key))
            return f"tensor:{key}"

    fake_safetensors = types.ModuleType("safetensors")
    fake_safetensors.safe_open = FakeSafeOpen  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "safetensors", fake_safetensors)

    index_path = Path("reference/glm-5.3-flash/model.safetensors.index.json")
    loaded = load_frozen_target_tensors(tmp_path, index_path, framework="pt", device="cpu")

    embed_key = "model.language_model.embed_tokens.weight"
    norm_key = "model.language_model.norm.weight"
    assert loaded == {
        "lm_head.weight": "tensor:lm_head.weight",
        embed_key: f"tensor:{embed_key}",
        norm_key: f"tensor:{norm_key}",
    }
    assert opened_calls == [
        (shard_1, "pt", "cpu"),
        (shard_62, "pt", "cpu"),
    ]
    assert fetched_keys == [
        ("model-00001-of-00062.safetensors", "lm_head.weight"),
        ("model-00001-of-00062.safetensors", embed_key),
        ("model-00062-of-00062.safetensors", norm_key),
    ]


def test_load_frozen_target_tensors_raises_when_shard_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_safetensors = types.ModuleType("safetensors")
    fake_safetensors.safe_open = lambda *_args, **_kwargs: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "safetensors", fake_safetensors)

    index_path = Path("reference/glm-5.3-flash/model.safetensors.index.json")
    with pytest.raises(FileNotFoundError, match=r"model-00001-of-00062\.safetensors"):
        load_frozen_target_tensors(tmp_path, index_path)
