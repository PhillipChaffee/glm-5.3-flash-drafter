import inspect
import json
import math
import struct
import sys
import types
import typing
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

import gpu.modal_workers.stage2_probes as stage2_mod
from glm_flash_drafter.budget import (
    DEFAULT_EXPERIMENT_ID,
    BudgetLedger,
    GateLedger,
)
from glm_flash_drafter.feature_cache import (
    CacheManifestV3,
    FeatureCacheWriter,
)
from glm_flash_drafter.features import FeatureSlot
from glm_flash_drafter.target_adapter import FROZEN_TARGET_TENSOR_KEYS
from gpu.modal_workers.common import DEFAULT_TARGET_MODEL_PATH, modal_gpu_spec
from gpu.modal_workers.stage1_capture import (
    build_tier_b_capture_pool_plan,
    load_candidate_c_slots,
)
from gpu.modal_workers.stage2_probes import (
    build_stage2_candidate_slots,
    deserialize_slots,
    format_subset_id,
    run_stage2_greedy_screen,
    run_stage2_preflight,
    serialize_slot,
)


def _float_to_bf16_bytes(values: list[float]) -> bytes:
    words: list[int] = []
    for val in values:
        bits = struct.unpack("<I", struct.pack("<f", val))[0]
        words.append(bits >> 16)
    return struct.pack(f"<{len(words)}H", *words)


def _pass_gates_through(gates_path: Path, target_gate: str) -> GateLedger:
    ledger = GateLedger(gates_path)
    ordered = (
        "gate_0_stack_parity",
        "gate_1_100k_smoke",
        "gate_2_probe_preflight",
    )
    for gate in ordered:
        ledger.record_pass(gate, evidence="test-pass")
        if gate == target_gate:
            break
    return ledger


def _flatten_nested(obj: object) -> list[float]:
    if isinstance(obj, list):
        out: list[float] = []
        for item in obj:
            out.extend(_flatten_nested(item))
        return out
    return [float(cast("float", obj))]


def _unflatten_nested(flat: list[float], dims: tuple[int, ...]) -> object:
    if len(dims) == 1:
        return flat[: dims[0]]
    stride = 1
    for dim_size in dims[1:]:
        stride *= dim_size
    return [
        _unflatten_nested(flat[i * stride : (i + 1) * stride], dims[1:]) for i in range(dims[0])
    ]


def _map_unary(obj: object, fn: Callable[[float], float]) -> object:
    if isinstance(obj, list):
        return [_map_unary(item, fn) for item in obj]
    return fn(float(cast("float", obj)))


type _FloatBinOp = Callable[[float, float], float]


def _is_nested_list(seq: list[object]) -> bool:
    return bool(seq) and isinstance(seq[0], list)


def _broadcast_binary_lists(
    left: list[object],
    right: list[object],
    fn: _FloatBinOp,
) -> object | None:
    left_nested = _is_nested_list(left)
    right_nested = _is_nested_list(right)
    if not left_nested and right_nested:
        return [_map_binary(left, row, fn) for row in right]
    if left_nested and not right_nested:
        return [_map_binary(row, right, fn) for row in left]
    return None


def _map_binary_lists(left: list[object], right: list[object], fn: _FloatBinOp) -> object:
    broadcasted = _broadcast_binary_lists(left, right, fn)
    if broadcasted is not None:
        return broadcasted
    if len(right) == 1 and len(left) > 1:
        return [_map_binary(x, right[0], fn) for x in left]
    if len(left) == 1 and len(right) > 1:
        return [_map_binary(left[0], y, fn) for y in right]
    return [_map_binary(x, y, fn) for x, y in zip(left, right, strict=True)]


def _map_binary(left: object, right: object, fn: _FloatBinOp) -> object:
    if isinstance(left, list) and isinstance(right, list):
        return _map_binary_lists(left, right, fn)
    if isinstance(left, list):
        return [_map_binary(x, right, fn) for x in left]
    if isinstance(right, list):
        return [_map_binary(left, y, fn) for y in right]
    return fn(float(cast("float", left)), float(cast("float", right)))


def test_stage2_local_entrypoint_annotations_are_modal_cli_primitives() -> None:
    allowed_primitives = (str, int, float, bool, types.NoneType)
    for fn in (run_stage2_preflight, run_stage2_greedy_screen):
        hints = typing.get_type_hints(fn)
        params = inspect.signature(fn).parameters
        for name in params:
            hint = hints[name]
            args = typing.get_args(hint)
            if args:
                assert all(arg in allowed_primitives for arg in args), (fn.__name__, name, hint)
            else:
                assert hint in allowed_primitives, (fn.__name__, name, hint)


def test_build_stage2_candidate_slots_covers_pool_depths_and_streams() -> None:
    slots = build_stage2_candidate_slots(include_concat4=True)
    slot_ids = {slot.slot_id for slot in slots}
    assert len(slot_ids) == len(slots)
    assert len(slots) == 75
    for expected in ("M3", "M4", "B30.S0", "M42", "M43", "M44", "M45", "B45.concat4", "M20"):
        assert expected in slot_ids

    no_concat = build_stage2_candidate_slots(include_concat4=False)
    assert len(no_concat) == 63
    assert all(slot.stream_mode != "concat4" for slot in no_concat)


def test_stage2_gpu_spec_is_single_h100() -> None:
    assert modal_gpu_spec("stage_2") == "H100:1"
    assert DEFAULT_TARGET_MODEL_PATH == "/weights/weights/target"


def test_slot_serialization_round_trip() -> None:
    slots = (
        FeatureSlot(2, "raw_mean"),
        FeatureSlot(29, "stream_0"),
        FeatureSlot(44, "concat4"),
    )
    raw = [serialize_slot(slot) for slot in slots]
    assert deserialize_slots(raw) == slots
    assert format_subset_id(slots) == "M3+B30.S0+B45.concat4"


def test_run_stage2_preflight_enforces_gate1_and_records_gate2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget_path = tmp_path / "budget.json"
    gates_path = tmp_path / "gates.json"
    BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=50.0)

    with pytest.raises(RuntimeError, match="gate_0_stack_parity"):
        run_stage2_preflight(budget_file=str(budget_path), gates_file=str(gates_path))
    initial_summary = BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary()
    assert initial_summary.completed_runs == 0

    _pass_gates_through(gates_path, "gate_1_100k_smoke")
    seen_timeouts: list[int] = []
    seen_kwargs: list[dict[str, object]] = []

    class FakeModalHandle:
        def with_options(self, *, timeout: int) -> "FakeModalHandle":
            seen_timeouts.append(timeout)
            return self

        def remote(self, **kwargs: object) -> dict[str, Any]:
            seen_kwargs.append(kwargs)
            return {
                "receipt": {
                    "run_id": kwargs["run_id"],
                    "elapsed_seconds": 45.0,
                    "gpu_usd": 0.05,
                    "cpu_ram_usd": 0.01,
                    "incremental_volume_gib": 0.0,
                },
                "preflight": True,
                "s_tau": 2.45,
                "mean_tvd": 0.31,
                "peak_vram_gib": 14.2,
                "elapsed_seconds": 45.0,
            }

    monkeypatch.setattr(stage2_mod, "_remote_stage2_preflight", FakeModalHandle())
    result = run_stage2_preflight(
        budget_file=str(budget_path),
        gates_file=str(gates_path),
        cache_dir="/experiment/tier_a",
        run_id="preflight_1",
        estimated_usd=2.0,
    )

    assert result["preflight"] is True
    assert len(seen_timeouts) == 1
    assert seen_timeouts[0] > 0
    assert seen_kwargs[0]["model_path"] == DEFAULT_TARGET_MODEL_PATH
    assert (tmp_path / "gate2_preflight.json").is_file()
    assert GateLedger(gates_path).status()["gate_2_probe_preflight"] is True
    summary = BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary()
    assert summary.completed_runs == 1
    assert summary.reserved_usd == 0.0


def test_run_stage2_greedy_screen_parallel_waves_elsi_and_candidate_c_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget_path = tmp_path / "budget.json"
    gates_path = tmp_path / "gates.json"
    out_dir = tmp_path / "out"
    BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=500.0)

    _pass_gates_through(gates_path, "gate_1_100k_smoke")
    with pytest.raises(RuntimeError, match="gate_2_probe_preflight"):
        run_stage2_greedy_screen(
            parallel_workers=4,
            budget_file=str(budget_path),
            gates_file=str(gates_path),
            out_dir=str(out_dir),
        )

    _pass_gates_through(gates_path, "gate_2_probe_preflight")

    compact_pool = (
        FeatureSlot(2, "raw_mean"),
        FeatureSlot(29, "stream_0"),
        FeatureSlot(43, "raw_mean"),
        FeatureSlot(44, "raw_mean"),
    )

    def fake_candidate_slots(*, include_concat4: bool = True) -> tuple[FeatureSlot, ...]:
        return compact_pool

    monkeypatch.setattr(stage2_mod, "build_stage2_candidate_slots", fake_candidate_slots)

    slot_weights = {
        "M3": 0.25,
        "B30.S0": 0.35,
        "M44": 0.45,
        "M45": 0.60,
    }
    dispatched_runs: list[tuple[str, int, tuple[str, ...], int]] = []

    class FakeProbeHandle:
        def __init__(self) -> None:
            self._timeout = 0

        def with_options(self, *, timeout: int) -> "FakeProbeHandle":
            cloned = FakeProbeHandle()
            cloned._timeout = timeout
            return cloned

        def remote(self, **kwargs: object) -> dict[str, Any]:
            raw_slots = cast("list[dict[str, Any]]", kwargs["slot_specs"])
            slot_ids = tuple(str(slot["slot_id"]) for slot in raw_slots)
            seed = int(cast("int", kwargs["seed"]))
            run_id = str(kwargs["run_id"])
            dispatched_runs.append((run_id, self._timeout, slot_ids, seed))
            base = 1.0 + sum(slot_weights[sid] for sid in slot_ids) + (seed - 42) * 0.01
            mean_tvd = max(0.05, 0.8 - 0.2 * sum(slot_weights[sid] for sid in slot_ids))
            return {
                "receipt": {
                    "run_id": run_id,
                    "elapsed_seconds": 12.0,
                    "gpu_usd": 0.02,
                    "cpu_ram_usd": 0.005,
                    "incremental_volume_gib": 0.0,
                },
                "subset_id": "+".join(slot_ids),
                "slots": raw_slots,
                "seed": seed,
                "s_tau": base,
                "mean_tvd": mean_tvd,
                "family_scores": {
                    "fam_a": base + 0.02,
                    "fam_b": base - 0.01,
                    "fam_c": base + 0.01,
                },
                "family_tvd": {"fam_a": mean_tvd, "fam_b": mean_tvd, "fam_c": mean_tvd},
                "length_buckets": {
                    "le_2048": {"s_tau": base + 0.05, "mean_tvd": mean_tvd, "num_anchors": 8},
                    "gt_2048": {
                        "s_tau": base - 0.05,
                        "mean_tvd": mean_tvd + 0.02,
                        "num_anchors": 4,
                    },
                },
                "elapsed_seconds": 12.0,
                "peak_vram_gib": 11.5,
            }

    monkeypatch.setattr(stage2_mod, "_remote_stage2_probe_fit", FakeProbeHandle())

    result = run_stage2_greedy_screen(
        parallel_workers=6,
        budget_file=str(budget_path),
        gates_file=str(gates_path),
        out_dir=str(out_dir),
        cache_dir="/experiment/tier_a",
        estimated_usd_per_fit=1.5,
        max_width_units=3,
        min_width_units=2,
        min_lcb_gain=0.01,
        enable_one_for_one_swap=True,
    )

    rankings_path = out_dir / "stage2_probe_rankings.json"
    candidate_c_path = out_dir / "candidate_c.json"
    assert rankings_path.is_file()
    assert candidate_c_path.is_file()
    assert result["candidate_c_path"] == str(candidate_c_path)

    loaded_slots = load_candidate_c_slots(candidate_c_path)
    assert [slot.slot_id for slot in loaded_slots] == ["M45", "M44", "B30.S0"]
    tier_b_plan = build_tier_b_capture_pool_plan(candidate_c_path)
    assert 29 in tier_b_plan.full_stream_decoders

    rankings = json.loads(rankings_path.read_text(encoding="utf-8"))
    assert len(rankings["single_slot_rankings"]) == 4
    assert rankings["single_slot_rankings"][0]["slot_id"] == "M45"
    assert rankings["single_slot_rankings"][0]["length_buckets"]["le_2048"]["num_anchors"] == 8
    assert rankings["single_slot_rankings"][0]["length_buckets"]["gt_2048"]["num_anchors"] == 4

    elsi = rankings["elsi_diagnostic"]
    assert set(elsi["elsi_s_tau"]) == {"2", "43", "44"}
    assert math.isclose(elsi["elsi_s_tau"]["44"], 1.0)
    assert math.isclose(elsi["elsi_s_tau"]["2"], 0.0)
    assert math.isclose(elsi["elsi_tvd"]["44"], 1.0)

    finalist = rankings["finalist_confirmation"]
    assert finalist["seeds"] == [42, 43, 44]
    assert len(finalist["per_seed"]) == 3
    assert finalist["length_buckets"]["le_2048"]["num_anchors"] == 8
    assert finalist["length_buckets"]["gt_2048"]["num_anchors"] == 4

    assert all(timeout > 0 for _, timeout, _, _ in dispatched_runs)
    finalist_dispatches = [item for item in dispatched_runs if "finalist_seed" in item[0]]
    assert len(finalist_dispatches) == 3
    summary = BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary()
    assert summary.reserved_usd == 0.0
    assert summary.completed_runs == len(dispatched_runs)


class _MiniTensor:
    """Lightweight pure-Python tensor supporting the ops used by _execute_stage2_probe_fit."""

    def __init__(self, data: object, *, dtype: str = "float32") -> None:
        self.data = data
        self.dtype = dtype

    @property
    def shape(self) -> tuple[int, ...]:
        dims: list[int] = []
        cur = self.data
        while isinstance(cur, list):
            dims.append(len(cur))
            cur = cur[0] if cur else 0
        return tuple(dims)

    def float(self) -> "_MiniTensor":
        return _MiniTensor(self.data, dtype="float32")

    def to(self, *, device: str | None = None, dtype: str | None = None) -> "_MiniTensor":
        return _MiniTensor(self.data, dtype=dtype or self.dtype)

    def detach(self) -> "_MiniTensor":
        return self

    def cpu(self) -> "_MiniTensor":
        return self

    def contiguous(self) -> "_MiniTensor":
        return self

    def clone(self) -> "_MiniTensor":
        return _MiniTensor(self.data, dtype=self.dtype)

    def view(self, dtype: str) -> "_MiniTensor":
        return _MiniTensor(self.data, dtype=dtype)

    def tolist(self) -> object:
        return self.data

    def reshape(self, *dims: int) -> "_MiniTensor":
        flat = _flatten_nested(self.data)
        known_product = 1
        for dim in dims:
            if dim != -1:
                known_product *= dim
        resolved = tuple(len(flat) // known_product if dim == -1 else dim for dim in dims)
        return _MiniTensor(_unflatten_nested(flat, resolved), dtype=self.dtype)

    def argmax(self, *, dim: int = -1) -> "_MiniTensor":
        assert dim == -1

        def _rec(obj: object) -> object:
            seq = cast("list[object]", obj)
            if seq and isinstance(seq[0], list):
                return [_rec(item) for item in seq]
            floats = [float(cast("float", v)) for v in seq]
            return max(range(len(floats)), key=lambda idx: floats[idx])

        return _MiniTensor(_rec(self.data), dtype="long")

    def transpose(self, dim0: int, dim1: int) -> "_MiniTensor":
        assert (dim0, dim1) == (0, 1)
        d0, d1, _d2 = self.shape
        rows = cast("list[list[object]]", self.data)
        out = [[rows[i][j] for i in range(d0)] for j in range(d1)]
        return _MiniTensor(out, dtype=self.dtype)

    def __getitem__(self, idx: object) -> "_MiniTensor":
        rows = cast("list[object]", self.data)
        if isinstance(idx, _MiniTensor):
            indices = cast("list[int]", idx.data)
            return _MiniTensor([rows[int(i)] for i in indices], dtype=self.dtype)
        return _MiniTensor(rows[cast("int", idx)], dtype=self.dtype)

    def pow(self, exp: int) -> "_MiniTensor":
        return _MiniTensor(_map_unary(self.data, lambda v: v**exp), dtype=self.dtype)

    def mean(self, *, dim: int | None = None, keepdim: bool = False) -> "_MiniTensor":
        if dim is None:
            flat = _flatten_nested(self.data)
            return _MiniTensor(sum(flat) / len(flat), dtype=self.dtype)
        assert dim == -1

        def _rec(obj: object) -> object:
            seq = cast("list[object]", obj)
            if seq and isinstance(seq[0], list):
                return [_rec(item) for item in seq]
            avg = sum(float(cast("float", v)) for v in seq) / len(seq)
            return [avg] if keepdim else avg

        return _MiniTensor(_rec(self.data), dtype=self.dtype)

    def sum(self, *, dim: int = -1) -> "_MiniTensor":
        assert dim == -1

        def _rec(obj: object) -> object:
            seq = cast("list[object]", obj)
            if seq and isinstance(seq[0], list):
                return [_rec(item) for item in seq]
            return sum(float(cast("float", v)) for v in seq)

        return _MiniTensor(_rec(self.data), dtype=self.dtype)

    def abs(self) -> "_MiniTensor":
        return _MiniTensor(_map_unary(self.data, abs), dtype=self.dtype)

    def exp(self) -> "_MiniTensor":
        return _MiniTensor(_map_unary(self.data, math.exp), dtype=self.dtype)

    def _binop(self, other: object, op: _FloatBinOp) -> "_MiniTensor":
        other_val = other.data if isinstance(other, _MiniTensor) else other
        return _MiniTensor(_map_binary(self.data, other_val, op), dtype=self.dtype)

    def __add__(self, other: object) -> "_MiniTensor":
        return self._binop(other, lambda a, b: a + b)

    def __sub__(self, other: object) -> "_MiniTensor":
        return self._binop(other, lambda a, b: a - b)

    def __mul__(self, other: object) -> "_MiniTensor":
        return self._binop(other, lambda a, b: a * b)

    def __rmul__(self, other: object) -> "_MiniTensor":
        return self._binop(other, lambda a, b: b * a)

    def __neg__(self) -> "_MiniTensor":
        return self._binop(-1.0, lambda a, b: a * b)

    def backward(self) -> None:
        return None


def _apply_linear_recursive(obj: object, weight_rows: list[list[float]]) -> object:
    seq = cast("list[object]", obj)
    if seq and isinstance(seq[0], list):
        return [_apply_linear_recursive(sub, weight_rows) for sub in seq]
    vec = cast("list[float]", seq)
    return [sum(v * w for v, w in zip(vec, row, strict=True)) for row in weight_rows]


def _fake_linear(x: _MiniTensor, weight: _MiniTensor) -> _MiniTensor:
    weight_rows = cast("list[list[float]]", weight.data)
    return _MiniTensor(_apply_linear_recursive(x.data, weight_rows), dtype="float32")


def _apply_softmax_recursive(obj: object) -> object:
    seq = cast("list[object]", obj)
    if seq and isinstance(seq[0], list):
        return [_apply_softmax_recursive(sub) for sub in seq]
    floats = [float(cast("float", v)) for v in seq]
    peak = max(floats)
    exps = [math.exp(v - peak) for v in floats]
    total = sum(exps)
    return [e / total for e in exps]


def _fake_softmax(x: _MiniTensor, *, dim: int = -1) -> _MiniTensor:
    assert dim == -1
    return _MiniTensor(_apply_softmax_recursive(x.data), dtype="float32")


def _fake_log_softmax(x: _MiniTensor, *, dim: int = -1) -> _MiniTensor:
    probs = _fake_softmax(x, dim=dim)
    return _MiniTensor(_map_unary(probs.data, lambda v: math.log(max(v, 1e-12))))


def _fake_silu(x: _MiniTensor) -> _MiniTensor:
    return _MiniTensor(_map_unary(x.data, lambda v: v / (1.0 + math.exp(-v))))


def _compute_fake_cross_entropy(
    logits: _MiniTensor,
    targets: _MiniTensor,
    *,
    reduction: str = "mean",
) -> _MiniTensor:
    probs = _fake_softmax(logits, dim=-1)
    prob_rows = cast("list[list[float]]", probs.data)
    target_indices = cast("list[int]", targets.data)
    losses = [
        -math.log(max(row[int(idx)], 1e-12))
        for row, idx in zip(prob_rows, target_indices, strict=True)
    ]
    if reduction == "none":
        return _MiniTensor(losses, dtype="float32")
    return _MiniTensor(sum(losses) / len(losses), dtype="float32")


def _build_fake_functional() -> types.SimpleNamespace:
    ce_calls: list[tuple[tuple[int, ...], tuple[int, ...], str]] = []

    def _cross_entropy(
        logits: _MiniTensor,
        targets: _MiniTensor,
        *,
        reduction: str = "mean",
    ) -> _MiniTensor:
        ce_calls.append((logits.shape, targets.shape, reduction))
        return _compute_fake_cross_entropy(logits, targets, reduction=reduction)

    return types.SimpleNamespace(
        linear=_fake_linear,
        softmax=_fake_softmax,
        log_softmax=_fake_log_softmax,
        cross_entropy=_cross_entropy,
        silu=_fake_silu,
        ce_calls=ce_calls,
    )


def _install_fake_probe_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.uint16 = "uint16"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.long = "long"  # type: ignore[attr-defined]

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    def _frombuffer(buf: bytearray, *, dtype: str) -> _MiniTensor:
        count = len(buf) // 2
        words = struct.unpack(f"<{count}H", buf)
        floats = [struct.unpack("<f", struct.pack("<I", w << 16))[0] for w in words]
        return _MiniTensor(floats, dtype=dtype)

    def _rsqrt(tensor: _MiniTensor) -> _MiniTensor:
        return _MiniTensor(
            _map_unary(tensor.data, lambda v: 1.0 / math.sqrt(v)), dtype=tensor.dtype
        )

    fake_functional = _build_fake_functional()

    def _make_tensor(
        data: list[object], *, dtype: str = "float32", device: str = "cpu"
    ) -> _MiniTensor:
        return _MiniTensor(list(data), dtype=dtype)

    def _stack(seq: list[_MiniTensor], *, dim: int = 0) -> _MiniTensor:
        return _MiniTensor([t.data for t in seq], dtype=seq[0].dtype)

    def _cat(seq: list[_MiniTensor], *, dim: int = -1) -> _MiniTensor:
        left_rows = cast("list[list[float]]", seq[0].data)
        right_rows = cast("list[list[float]]", seq[1].data)
        return _MiniTensor(
            [a + b for a, b in zip(left_rows, right_rows, strict=True)],
            dtype="float32",
        )

    class _FakeLinear:
        def __init__(
            self,
            in_f: int,
            out_f: int,
            *,
            bias: bool = False,
            device: str = "cpu",
        ) -> None:
            assert bias is False
            self.weight = _MiniTensor([[0.05] * in_f for _ in range(out_f)])

        def parameters(self) -> list[_MiniTensor]:
            return [self.weight]

        def __call__(self, x: _MiniTensor) -> _MiniTensor:
            return cast("_MiniTensor", fake_functional.linear(x, self.weight))

    class _FakeAdamW:
        def __init__(self, params: list[_MiniTensor], *, lr: float) -> None:
            self.params = params
            self.lr = lr

        def zero_grad(self) -> None:
            return None

        def step(self) -> None:
            return None

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: int(4.5 * (1024**3)),
    )
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_torch.no_grad = _NoGrad  # type: ignore[attr-defined]
    fake_torch.manual_seed = lambda _s: None  # type: ignore[attr-defined]
    fake_torch.frombuffer = _frombuffer  # type: ignore[attr-defined]
    fake_torch.rsqrt = _rsqrt  # type: ignore[attr-defined]
    fake_torch.tensor = _make_tensor  # type: ignore[attr-defined]
    fake_torch.stack = _stack  # type: ignore[attr-defined]
    fake_torch.cat = _cat  # type: ignore[attr-defined]
    fake_torch.nn = types.SimpleNamespace(  # type: ignore[attr-defined]
        Linear=_FakeLinear,
        functional=fake_functional,
    )
    fake_torch.optim = types.SimpleNamespace(AdamW=_FakeAdamW)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def test_decode_bf16_matrix_transposes_slot_major_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_probe_torch(monkeypatch)
    torch_mod = sys.modules["torch"]
    slot0 = _float_to_bf16_bytes([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    slot1 = _float_to_bf16_bytes([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    decoded = cast(
        "_MiniTensor",
        stage2_mod._decode_bf16_matrix(slot0 + slot1, 3, 2, 2, torch_mod),
    )
    assert decoded.shape == (3, 4)
    assert decoded.tolist() == [
        [1.0, 2.0, 10.0, 11.0],
        [3.0, 4.0, 12.0, 13.0],
        [5.0, 6.0, 14.0, 15.0],
    ]


def test_execute_stage2_probe_fit_and_preflight_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_probe_torch(monkeypatch)
    hidden_size = 4
    vocab_size = 6
    horizons = 2

    cache_dir = tmp_path / "tier_a_cache"
    manifest = CacheManifestV3(
        version=3,
        target_revision="rev-test",
        slots=(FeatureSlot(43, "raw_mean"), FeatureSlot(44, "raw_mean")),
        teacher_slot_id="M45",
        hidden_size=hidden_size,
        dtype="bfloat16",
        metadata={"tier": "a"},
    )
    writer = FeatureCacheWriter(cache_dir, manifest, max_shard_bytes=1024 * 1024)
    samples = [
        ("rec_train_0", "fam_0", "train", (0, 1, 2, 3, 4, 5)),
        ("rec_val_0", "fam_1", "val", (1, 2, 3, 4, 5, 0)),
        ("rec_val_1", "fam_2", "val", (2, 3, 4, 5, 0, 1)),
    ]
    for rec_id, family, split, token_ids in samples:
        seq_len = len(token_ids)
        vec_bytes = _float_to_bf16_bytes([0.25] * (seq_len * hidden_size))
        writer.write_sample(
            record_id=rec_id,
            family=family,
            split=split,
            token_ids=token_ids,
            attention_mask=(1,) * seq_len,
            loss_mask=(0, 1, 1, 1, 1, 1),
            slot_payloads={"M44": vec_bytes, "M45": vec_bytes},
            teacher_bytes=vec_bytes,
        )
    writer.close()

    frozen_calls: list[tuple[Path, Path, str, str]] = []

    def fake_load_frozen(
        model_dir: Path,
        shard_index_path: Path,
        *,
        framework: str = "pt",
        device: str = "cpu",
    ) -> dict[str, Any]:
        frozen_calls.append((model_dir, shard_index_path, framework, device))
        return {
            "lm_head.weight": _MiniTensor([[0.1] * hidden_size for _ in range(vocab_size)]),
            "model.language_model.embed_tokens.weight": _MiniTensor(
                [[0.2] * hidden_size for _ in range(vocab_size)]
            ),
            "model.language_model.norm.weight": _MiniTensor([1.0] * hidden_size),
        }

    monkeypatch.setattr(stage2_mod, "load_frozen_target_tensors", fake_load_frozen)

    fit_result = stage2_mod._execute_stage2_probe_fit(
        cache_dir=str(cache_dir),
        slot_specs=[
            serialize_slot(FeatureSlot(43, "raw_mean")),
            serialize_slot(FeatureSlot(44, "raw_mean")),
        ],
        seed=42,
        run_id="fit_unit",
        model_path=str(tmp_path / "weights"),
        bottleneck_rank=8,
        horizons=horizons,
        chunk_size_anchors=2,
        train_steps=3,
        long_context_threshold=2,
    )

    assert len(frozen_calls) == 1
    assert frozen_calls[0][1].name == "model.safetensors.index.json"
    assert fit_result["subset_id"] == "M44+M45"
    assert fit_result["receipt"]["run_id"] == "fit_unit"
    assert math.isclose(fit_result["peak_vram_gib"], 4.5)
    assert set(fit_result["family_scores"]) == {"fam_1", "fam_2"}
    assert fit_result["length_buckets"]["le_2048"]["num_anchors"] > 0
    assert fit_result["length_buckets"]["gt_2048"]["num_anchors"] > 0
    assert 1.0 <= fit_result["s_tau"] <= 1.0 + horizons

    preflight_result = stage2_mod._execute_stage2_preflight(
        cache_dir=str(cache_dir),
        model_path=str(tmp_path / "weights"),
        run_id="preflight_unit",
        bottleneck_rank=8,
        horizons=horizons,
        chunk_size_anchors=2,
        train_steps=2,
        long_context_threshold=2,
    )
    assert preflight_result["preflight"] is True
    assert preflight_result["frozen_tensor_keys"] == list(FROZEN_TARGET_TENSOR_KEYS)
    assert preflight_result["subset_id"] == "M45"


def test_build_shuffled_step_batches_covers_full_epoch_and_varies_across_seeds() -> None:
    batches_seed42 = stage2_mod._build_shuffled_step_batches(
        num_examples=10, chunk_size=4, train_steps=5, seed=42
    )
    batches_seed42_repeat = stage2_mod._build_shuffled_step_batches(
        num_examples=10, chunk_size=4, train_steps=5, seed=42
    )
    batches_seed43 = stage2_mod._build_shuffled_step_batches(
        num_examples=10, chunk_size=4, train_steps=5, seed=43
    )

    assert batches_seed42 == batches_seed42_repeat
    assert batches_seed42 != batches_seed43

    flat_indices = [idx for batch in batches_seed42 for idx in batch]
    assert len(flat_indices) == 20
    # First epoch (indices 0..9) must visit every example exactly once.
    first_epoch = flat_indices[:10]
    second_epoch = flat_indices[10:20]
    assert sorted(first_epoch) == list(range(10))
    assert sorted(second_epoch) == list(range(10))
    assert first_epoch != list(range(10))
    assert first_epoch != second_epoch


def test_probe_fit_applies_rmsnorm_to_pred_hidden_and_uses_argmax_ce(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_probe_torch(monkeypatch)
    hidden_size = 4
    vocab_size = 6
    horizons = 2

    cache_dir = tmp_path / "rmsnorm_cache"
    manifest = CacheManifestV3(
        version=3,
        target_revision="rev-test",
        slots=(FeatureSlot(44, "raw_mean"),),
        teacher_slot_id="M45",
        hidden_size=hidden_size,
        dtype="bfloat16",
        metadata={"tier": "a"},
    )
    writer = FeatureCacheWriter(cache_dir, manifest, max_shard_bytes=1024 * 1024)
    for rec_id, fam, split in (("r0", "f0", "train"), ("r1", "f1", "val")):
        vec_bytes = _float_to_bf16_bytes([0.25] * (4 * hidden_size))
        writer.write_sample(
            record_id=rec_id,
            family=fam,
            split=split,
            token_ids=(0, 1, 2, 3),
            attention_mask=(1, 1, 1, 1),
            loss_mask=(0, 1, 1, 1),
            slot_payloads={"M45": vec_bytes},
            teacher_bytes=vec_bytes,
        )
    writer.close()

    monkeypatch.setattr(
        stage2_mod,
        "load_frozen_target_tensors",
        lambda *_a, **_kw: {
            "lm_head.weight": _MiniTensor([[0.1] * hidden_size for _ in range(vocab_size)]),
            "model.language_model.embed_tokens.weight": _MiniTensor(
                [[0.2] * hidden_size for _ in range(vocab_size)]
            ),
            "model.language_model.norm.weight": _MiniTensor([1.0] * hidden_size),
        },
    )

    rmsnorm_calls = 0
    original_rmsnorm = stage2_mod._apply_rmsnorm

    def counting_rmsnorm(tensor: object, weight: object, torch_mod: object) -> object:
        nonlocal rmsnorm_calls
        rmsnorm_calls += 1
        return original_rmsnorm(tensor, weight, torch_mod)

    monkeypatch.setattr(stage2_mod, "_apply_rmsnorm", counting_rmsnorm)

    stage2_mod._execute_stage2_probe_fit(
        cache_dir=str(cache_dir),
        slot_specs=[serialize_slot(FeatureSlot(44, "raw_mean"))],
        seed=42,
        run_id="rmsnorm_ce_check",
        model_path=str(tmp_path / "weights"),
        bottleneck_rank=4,
        horizons=horizons,
        chunk_size_anchors=2,
        train_steps=3,
    )

    # 3 train steps * 2 calls (teacher + pred_hidden) + 1 eval chunk * 2 calls = 8
    assert rmsnorm_calls == 8
    ce_calls = sys.modules["torch"].nn.functional.ce_calls
    assert len(ce_calls) == 3
    assert all(reduction == "none" for _, _, reduction in ce_calls)
    assert all(logits_shape[1] == vocab_size for logits_shape, _, _ in ce_calls)


def test_dispatch_probe_wave_chunks_into_bounded_sub_waves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Cap is $50; 10 runs at $10 estimate each ($100 total) would fail as one wave,
    # but with parallel_workers=2 (sub-wave size 4 -> $40 max reserved) and $1 actuals
    # per run, bounded sub-waves reconcile cleanly under the $50 cap.
    budget_path = tmp_path / "budget.json"
    ledger = BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=50.0)
    run_specs = [(f"swap_{i:02d}", 10.0) for i in range(10)]
    kwargs_by_id = {run_id: {"run_id": run_id} for run_id, _ in run_specs}

    class FakeHandle:
        def with_options(self, *, timeout: int) -> "FakeHandle":
            return self

        def remote(self, **kwargs: object) -> dict[str, Any]:
            return {
                "receipt": {
                    "run_id": str(kwargs["run_id"]),
                    "elapsed_seconds": 10.0,
                    "gpu_usd": 1.0,
                    "cpu_ram_usd": 0.0,
                    "incremental_volume_gib": 0.0,
                },
                "s_tau": 2.0,
            }

    monkeypatch.setattr(stage2_mod, "_remote_stage2_probe_fit", FakeHandle())

    results = stage2_mod._dispatch_probe_wave(
        ledger,
        run_specs=run_specs,
        kwargs_by_run_id=kwargs_by_id,
        parallel_workers=2,
    )
    assert len(results) == 10
    summary = ledger.summary()
    assert summary.completed_runs == 10
    assert summary.reserved_usd == 0.0
    assert math.isclose(summary.spent_usd, 10.0)
