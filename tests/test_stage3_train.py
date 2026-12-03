import importlib
import inspect
import json
import math
import random
import sys
import types
import typing
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import pytest

import gpu.modal_workers.stage3_train as stage3_mod
from glm_flash_drafter.budget import (
    DEFAULT_EXPERIMENT_ID,
    BudgetCapExceededError,
    BudgetLedger,
    GateLedger,
)
from glm_flash_drafter.drafter import GlmDrafterConfig
from glm_flash_drafter.feature_cache import (
    BF16_ELEMENT_BYTES,
    CacheManifestV3,
    FeatureCacheReader,
    FeatureCacheWriter,
)
from glm_flash_drafter.features import CANONICAL_ARMS, HIDDEN_SIZE, FeatureSlot
from glm_flash_drafter.offline_eval import AnchorEvalRecord, summarize_offline_arm
from glm_flash_drafter.trainer import RESUME_METADATA_FILENAME, assert_matched_shared_init
from gpu.modal_workers.stage3_train import (
    FINALISTS_FILENAME,
    RANKINGS_FILENAME,
    deserialize_feature_set,
    load_candidate_c_feature_set,
    resolve_stage3_arms,
    run_stage3_arm,
    run_stage3_parallel_arms,
    run_stage3_parallel_offline_eval,
    serialize_feature_set,
)


def _seed_prerequisite_gates(gates_path: Path, *, up_to: str) -> GateLedger:
    ledger = GateLedger(gates_path)
    ordered = (
        "gate_0_stack_parity",
        "gate_1_100k_smoke",
        "gate_2_probe_preflight",
        "gate_3a_single_arm_resume",
    )
    for gate in ordered:
        ledger.record_pass(gate, evidence="test-prereq")
        if gate == up_to:
            break
    return ledger


class _FakeModalHandle:
    def __init__(self, responder: Callable[..., dict[str, Any]]) -> None:
        self._responder = responder
        self.timeouts: list[int] = []
        self.gpus: list[str | None] = []
        self.calls: list[dict[str, Any]] = []

    def with_options(self, *, timeout: int, gpu: str | None = None) -> "_FakeModalHandle":
        self.timeouts.append(timeout)
        self.gpus.append(gpu)
        return self

    def remote(self, **kwargs: object) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self._responder(**kwargs)


def test_local_entrypoint_annotations_are_modal_cli_primitives() -> None:
    allowed_primitives = (str, int, float, bool, types.NoneType)
    for fn in (run_stage3_arm, run_stage3_parallel_arms, run_stage3_parallel_offline_eval):
        hints = typing.get_type_hints(fn)
        params = inspect.signature(fn).parameters
        for name in params:
            hint = hints[name]
            args = typing.get_args(hint)
            if args:
                assert all(arg in allowed_primitives for arg in args), (fn.__name__, name, hint)
            else:
                assert hint in allowed_primitives, (fn.__name__, name, hint)


def test_resolve_stage3_arms_deduplicates_candidate_c(tmp_path: Path) -> None:
    distinct_path = tmp_path / "candidate_c_distinct.json"
    distinct_path.write_text(
        json.dumps(
            {
                "slots": [
                    {"decoder_index": 35, "stream_mode": "raw_mean"},
                    {"decoder_index": 43, "stream_mode": "raw_mean"},
                    {"decoder_index": 11, "stream_mode": "stream_2"},
                ]
            }
        ),
        encoding="utf-8",
    )
    suite_8 = resolve_stage3_arms(distinct_path)
    assert [arm.name for arm in suite_8] == ["H", "A", "B", "D", "E", "F", "G", "C"]

    # Candidate C duplicating canonical Arm G must be deduplicated out.
    dup_path = tmp_path / "candidate_c_dup.json"
    dup_path.write_text(
        json.dumps(serialize_feature_set(CANONICAL_ARMS["G"])),
        encoding="utf-8",
    )
    loaded_dup = load_candidate_c_feature_set(dup_path)
    assert loaded_dup.name == "C"
    assert loaded_dup.slots == CANONICAL_ARMS["G"].slots

    suite_7 = resolve_stage3_arms(dup_path)
    assert [arm.name for arm in suite_7] == ["H", "A", "B", "D", "E", "F", "G"]

    roundtrip = deserialize_feature_set("G", serialize_feature_set(CANONICAL_ARMS["G"]))
    assert roundtrip == CANONICAL_ARMS["G"]


def test_run_stage3_arm_gate3a_reserves_budget_verifies_resume_and_records_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget_path = tmp_path / "budget.json"
    gates_path = tmp_path / "gates.json"
    artifacts_dir = tmp_path / "runs"
    BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=200.0)
    _seed_prerequisite_gates(gates_path, up_to="gate_2_probe_preflight")

    handle = _FakeModalHandle(
        lambda **kw: {
            "receipt": {
                "run_id": kw["run_id"],
                "elapsed_seconds": 180.0,
                "gpu_usd": 1.2,
                "cpu_ram_usd": 0.05,
                "incremental_volume_gib": 0.4,
            },
            "arm_name": kw["arm_name"],
            "step": 10,
            "tokens_seen": 1024,
            "final_loss": 0.42,
            "checkpoint_dir": f"{kw['checkpoints_root']}/{kw['arm_name']}",
            "resume_verified": bool(kw["verify_resume"]),
            "teacher_norm_frozen": True,
        }
    )
    monkeypatch.setattr(stage3_mod, "_remote_stage3_train_arm", handle)

    result = run_stage3_arm(
        arm="H",
        verify_resume=True,
        budget_file=str(budget_path),
        gates_file=str(gates_path),
        artifacts_dir=str(artifacts_dir),
        estimated_usd=25.0,
    )
    assert result["arm_name"] == "H"
    assert result["resume_verified"] is True
    assert GateLedger(gates_path).status()["gate_3a_single_arm_resume"] is True
    assert (artifacts_dir / "stage3_train_H.json").is_file()
    assert handle.calls[0]["serialized_slots"] == serialize_feature_set(CANONICAL_ARMS["H"])
    assert handle.timeouts[0] > 0

    summary = BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary()
    assert summary.completed_runs == 1
    assert summary.reserved_usd == 0.0
    assert math.isclose(summary.spent_usd, 1.25)

    # If remote worker fails resume verification, Gate 3a must raise.
    bad_handle = _FakeModalHandle(
        lambda **kw: {
            "receipt": {
                "run_id": kw["run_id"],
                "elapsed_seconds": 60.0,
                "gpu_usd": 0.5,
                "cpu_ram_usd": 0.0,
                "incremental_volume_gib": 0.0,
            },
            "arm_name": kw["arm_name"],
            "step": 1,
            "tokens_seen": 64,
            "checkpoint_dir": "/experiment/checkpoints/A",
            "resume_verified": False,
        }
    )
    monkeypatch.setattr(stage3_mod, "_remote_stage3_train_arm", bad_handle)
    with pytest.raises(RuntimeError, match="resume_verified"):
        run_stage3_arm(
            arm="A",
            verify_resume=True,
            budget_file=str(budget_path),
            gates_file=str(gates_path),
            artifacts_dir=str(artifacts_dir),
            run_id="stage3_train_A_bad_resume",
            estimated_usd=10.0,
        )


def test_run_stage3_parallel_arms_fans_out_remaining_arms_and_deduplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget_path = tmp_path / "budget.json"
    gates_path = tmp_path / "gates.json"
    artifacts_dir = tmp_path / "runs"
    BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=1000.0)
    _seed_prerequisite_gates(gates_path, up_to="gate_3a_single_arm_resume")

    candidate_c_path = tmp_path / "candidate_c.json"
    candidate_c_path.write_text(
        json.dumps(
            {
                "slots": [
                    {"decoder_index": 11, "stream_mode": "stream_2"},
                    {"decoder_index": 43, "stream_mode": "raw_mean"},
                ]
            }
        ),
        encoding="utf-8",
    )

    handle = _FakeModalHandle(
        lambda **kw: {
            "receipt": {
                "run_id": kw["run_id"],
                "elapsed_seconds": 300.0,
                "gpu_usd": 2.0,
                "cpu_ram_usd": 0.1,
                "incremental_volume_gib": 0.5,
            },
            "arm_name": kw["arm_name"],
            "step": 50,
            "tokens_seen": 10_000,
            "checkpoint_dir": f"{kw['checkpoints_root']}/{kw['arm_name']}",
            "resume_verified": False,
            "teacher_norm_frozen": True,
            "trunk_hashes": {"layers.0.weight": "shared-trunk-sha"},
            "fc_block_hashes": {
                f"M{s['decoder_index'] + 1}"
                if s["stream_mode"] == "raw_mean"
                else f"B{s['decoder_index'] + 1}.S{s['stream_mode'].removeprefix('stream_')}": (
                    f"slot-{s['decoder_index']}-{s['stream_mode']}"
                )
                for s in kw["serialized_slots"]
            },
        }
    )
    monkeypatch.setattr(stage3_mod, "_remote_stage3_train_arm", handle)

    summary = run_stage3_parallel_arms(
        candidate_c=str(candidate_c_path),
        budget_file=str(budget_path),
        gates_file=str(gates_path),
        artifacts_dir=str(artifacts_dir),
        estimated_usd_per_arm=40.0,
    )
    assert summary["launched_arms"] == ["A", "B", "D", "E", "F", "G", "C"]
    assert summary["deduplicated_suite"] == ["H", "A", "B", "D", "E", "F", "G", "C"]
    assert len(handle.calls) == 7
    assert (artifacts_dir / "stage3_train_wave_summary.json").is_file()
    assert (artifacts_dir / "stage3_train_C.json").is_file()

    ledger_summary = BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary()
    assert ledger_summary.completed_runs == 7
    assert ledger_summary.reserved_usd == 0.0
    assert math.isclose(ledger_summary.spent_usd, 7 * 2.1)

    # Cap enforcement: 6 arms * $40 = $240 > $100 cap must fail with zero reservations.
    tight_budget = tmp_path / "tight_budget.json"
    BudgetLedger(tight_budget, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=100.0)
    with pytest.raises(BudgetCapExceededError):
        run_stage3_parallel_arms(
            candidate_c=None,
            budget_file=str(tight_budget),
            gates_file=str(gates_path),
            artifacts_dir=str(artifacts_dir),
            estimated_usd_per_arm=40.0,
        )
    tight_summary = BudgetLedger(tight_budget, experiment_id=DEFAULT_EXPERIMENT_ID).summary()
    assert tight_summary.reserved_usd == 0.0


def test_run_stage3_parallel_arms_requires_gate3a_prereq(tmp_path: Path) -> None:
    budget_path = tmp_path / "budget.json"
    gates_path = tmp_path / "gates.json"
    BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=1000.0)
    _seed_prerequisite_gates(gates_path, up_to="gate_2_probe_preflight")

    with pytest.raises(RuntimeError, match="gate_3a_single_arm_resume"):
        run_stage3_parallel_arms(
            budget_file=str(budget_path),
            gates_file=str(gates_path),
        )
    # Prerequisite check must also block offline eval and Gate 3a before reserving budget.
    with pytest.raises(RuntimeError, match="gate_3a_single_arm_resume"):
        run_stage3_parallel_offline_eval(
            budget_file=str(budget_path),
            gates_file=str(gates_path),
        )
    empty_gates = tmp_path / "empty_gates.json"
    with pytest.raises(RuntimeError, match="gate_0_stack_parity"):
        run_stage3_arm(
            arm="H",
            verify_resume=True,
            budget_file=str(budget_path),
            gates_file=str(empty_gates),
        )
    assert (
        BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary().reserved_usd == 0.0
    )


def test_stage3_h200_forwards_gpu_spec_and_verifies_against_gate3a_arm_h(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget_path = tmp_path / "budget.json"
    gates_path = tmp_path / "gates.json"
    artifacts_dir = tmp_path / "runs"
    BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=1000.0)
    _seed_prerequisite_gates(gates_path, up_to="gate_3a_single_arm_resume")

    # Seed a Gate 3a Arm H artifact with a specific trunk hash.
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "stage3_train_H.json").write_text(
        json.dumps(
            {
                "arm_name": "H",
                "trunk_hashes": {"layers.0.weight": "arm-h-trunk-sha"},
                "fc_block_hashes": {"M44": "slot-43-raw_mean"},
            }
        ),
        encoding="utf-8",
    )

    handle = _FakeModalHandle(
        lambda **kw: {
            "receipt": {
                "run_id": kw["run_id"],
                "elapsed_seconds": 60.0,
                "gpu_usd": 0.5,
                "cpu_ram_usd": 0.0,
                "incremental_volume_gib": 0.0,
            },
            "arm_name": kw["arm_name"],
            "step": 1,
            "tokens_seen": 16,
            "checkpoint_dir": f"/experiment/checkpoints/{kw['arm_name']}",
            "trunk_hashes": {"layers.0.weight": "diverged-trunk-sha"},
            "fc_block_hashes": {"M44": "slot-43-raw_mean"},
        }
    )
    monkeypatch.setattr(stage3_mod, "_remote_stage3_train_arm", handle)

    with pytest.raises(ValueError, match="shared trunk hash mismatch"):
        run_stage3_parallel_arms(
            stage="stage_3_h200",
            budget_file=str(budget_path),
            gates_file=str(gates_path),
            artifacts_dir=str(artifacts_dir),
            estimated_usd_per_arm=20.0,
        )
    assert handle.gpus == ["H200:1"] * 6


def test_run_stage3_parallel_offline_eval_ranks_all_arms_and_writes_top2_finalists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget_path = tmp_path / "budget.json"
    gates_path = tmp_path / "gates.json"
    out_dir = tmp_path / "eval_out"
    BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=500.0)
    _seed_prerequisite_gates(gates_path, up_to="gate_3a_single_arm_resume")

    candidate_c_path = tmp_path / "candidate_c.json"
    candidate_c_path.write_text(
        json.dumps(
            {
                "slots": [
                    {"decoder_index": 35, "stream_mode": "raw_mean"},
                    {"decoder_index": 43, "stream_mode": "raw_mean"},
                ]
            }
        ),
        encoding="utf-8",
    )

    arm_overlaps = {
        "H": 0.70,
        "A": 0.72,
        "B": 0.68,
        "D": 0.75,
        "E": 0.71,
        "F": 0.85,
        "G": 0.73,
        "C": 0.90,
    }

    def _fake_eval(**kw: object) -> dict[str, Any]:
        arm = str(kw["arm_name"])
        ov = arm_overlaps[arm]
        records = [
            AnchorEvalRecord(
                family_id=f"code_fam{i}",
                domain="code",
                context_len=512,
                full_eight_eligible=True,
                overlaps=(ov,) * 8,
            )
            for i in range(4)
        ]
        report = summarize_offline_arm(arm, records)
        return {
            "receipt": {
                "run_id": kw["run_id"],
                "elapsed_seconds": 90.0,
                "gpu_usd": 0.5,
                "cpu_ram_usd": 0.02,
                "incremental_volume_gib": 0.0,
            },
            "arm_name": arm,
            "checkpoint_dir": f"{kw['checkpoints_root']}/{arm}",
            "report": {
                "arm_name": report.arm_name,
                "s_tau": report.s_tau,
                "survival_by_pos": list(report.survival_by_pos),
                "mean_overlap_by_pos": list(report.mean_overlap_by_pos),
                "eligible_anchor_count": report.eligible_anchor_count,
                "censored_block_count": report.censored_block_count,
                "by_domain_s_tau": report.by_domain_s_tau,
                "by_length_bin_s_tau": report.by_length_bin_s_tau,
                "family_s_tau": report.family_s_tau,
            },
        }

    handle = _FakeModalHandle(_fake_eval)
    monkeypatch.setattr(stage3_mod, "_remote_stage3_offline_eval_arm", handle)

    result = run_stage3_parallel_offline_eval(
        candidate_c=str(candidate_c_path),
        out_dir=str(out_dir),
        budget_file=str(budget_path),
        gates_file=str(gates_path),
        estimated_usd_per_arm=8.0,
    )
    assert len(handle.calls) == 8
    assert [row["arm_name"] for row in result["finalists"]] == ["C", "F"]
    assert GateLedger(gates_path).status()["gate_3b_all_arms_ranked"] is True

    rankings_file = out_dir / RANKINGS_FILENAME
    finalists_file = out_dir / FINALISTS_FILENAME
    assert rankings_file.is_file()
    assert finalists_file.is_file()

    finalists_data = json.loads(finalists_file.read_text(encoding="utf-8"))
    assert finalists_data["control_arm"] == "H"
    assert [item["arm_name"] for item in finalists_data["finalists"]] == ["C", "F"]
    assert finalists_data["finalists"][0]["checkpoint_dir"] == "/experiment/checkpoints/C"
    assert len(finalists_data["finalists"][0]["slots"]) == 2


class _MiniTensor:
    """Minimal mock tensor supporting Stage 3 train & eval ops with data/slice/backward tracking."""

    backward_calls: int = 0

    def __init__(  # noqa: PLR0913 - test mock tensor attributes
        self,
        shape: tuple[int, ...],
        *,
        value: float = 0.25,
        requires_grad: bool = False,
        data: object = None,
        slice_bounds: tuple[int, int] | None = None,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> None:
        self.shape = shape
        self.value = value
        self.requires_grad = requires_grad
        self.device = device
        self.dtype = dtype
        self.data = data
        self.slice_bounds = slice_bounds

    def to(self, *args: object, **kwargs: object) -> "_MiniTensor":
        new_dtype = str(kwargs["dtype"]) if "dtype" in kwargs else self.dtype
        new_device = (
            str(kwargs["device"])
            if "device" in kwargs
            else (str(args[0]) if args and isinstance(args[0], str) else self.device)
        )
        return _MiniTensor(
            self.shape,
            value=self.value,
            requires_grad=self.requires_grad,
            data=self.data,
            slice_bounds=self.slice_bounds,
            dtype=new_dtype,
            device=new_device,
        )

    def detach(self) -> "_MiniTensor":
        return self

    def contiguous(self) -> "_MiniTensor":
        return self

    def clone(self) -> "_MiniTensor":
        return _MiniTensor(
            self.shape, value=self.value, requires_grad=self.requires_grad, data=self.data
        )

    def view(self, dtype: object = "bfloat16") -> "_MiniTensor":
        return _MiniTensor(self.shape, value=self.value, dtype=str(dtype))

    def reshape(self, *shape: object) -> "_MiniTensor":
        raw = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        return _MiniTensor(tuple(int(str(d)) for d in raw), value=self.value, dtype=self.dtype)

    def permute(self, *dims: int) -> "_MiniTensor":
        return _MiniTensor(tuple(self.shape[d] for d in dims), value=self.value, dtype=self.dtype)

    def unsqueeze(self, dim: int) -> "_MiniTensor":
        dims = list(self.shape)
        dims.insert(dim if dim >= 0 else len(dims) + dim + 1, 1)
        return _MiniTensor(tuple(dims), value=self.value, data=self.data, dtype=self.dtype)

    def squeeze(self, dim: int) -> "_MiniTensor":
        dims = list(self.shape)
        if dims and dims[dim] == 1:
            dims.pop(dim)
        return _MiniTensor(tuple(dims), value=self.value, data=self.data, dtype=self.dtype)

    def expand(self, *sizes: int) -> "_MiniTensor":
        out = tuple(orig if sz == -1 else sz for orig, sz in zip(self.shape, sizes, strict=True))
        return _MiniTensor(out, value=self.value, dtype=self.dtype)

    def normal_(self, *, generator: object = None, **_kwargs: object) -> "_MiniTensor":
        seed = int(getattr(generator, "seed", 0)) if generator is not None else 0
        self.value = random.Random(seed).uniform(-0.02, 0.02)  # noqa: S311
        return self

    def fill_(self, val: float) -> "_MiniTensor":
        self.value = float(val)
        return self

    def zero_(self) -> "_MiniTensor":
        self.value = 0.0
        return self

    def copy_(self, other: object) -> "_MiniTensor":
        if isinstance(other, _MiniTensor):
            self.value = other.value
        return self

    def numpy(self) -> "_MiniTensor":
        return self

    def tobytes(self) -> bytes:
        return f"{self.shape}:{self.value:.12f}".encode()

    def item(self) -> float:
        return float(self.value)

    def tolist(self) -> list[float]:
        length = self.shape[-1] if self.shape else 1
        return [float(self.value)] * length

    def abs(self) -> "_MiniTensor":
        return _MiniTensor(self.shape, value=abs(self.value))

    def argmax(self, dim: int) -> "_MiniTensor":
        shape = list(self.shape)
        shape.pop(dim)
        return _MiniTensor(tuple(shape), dtype="long")

    def clamp(self, lo: float, hi: float) -> "_MiniTensor":
        return _MiniTensor(self.shape, value=max(lo, min(hi, self.value)))

    def sum(self, dim: int | None = None) -> "_MiniTensor":
        if dim is None:
            return _MiniTensor((), value=self.value)
        dims = list(self.shape)
        dims.pop(dim)
        return _MiniTensor(tuple(dims), value=self.value)

    def backward(self) -> None:
        _MiniTensor.backward_calls += 1

    def __getitem__(self, idx: object) -> "_MiniTensor":
        if isinstance(idx, tuple) and len(idx) == 2 and isinstance(idx[1], slice):
            start, stop = idx[1].start or 0, idx[1].stop or self.shape[1]
            return _MiniTensor(
                (self.shape[0], stop - start), value=self.value, slice_bounds=(start, stop)
            )
        if isinstance(idx, tuple) and len(idx) == 3 and isinstance(idx[1], slice):
            start, stop = idx[1].start or 0, idx[1].stop or self.shape[1]
            return _MiniTensor(
                (self.shape[0], stop - start, self.shape[2]),
                value=self.value,
                slice_bounds=(start, stop),
                dtype=self.dtype,
            )
        return self

    def _scalar(self, other: object) -> float:
        return other.value if isinstance(other, _MiniTensor) else float(str(other))

    def __add__(self, other: object) -> "_MiniTensor":
        return _MiniTensor(self.shape, value=self.value + self._scalar(other))

    def __radd__(self, other: object) -> "_MiniTensor":
        return self.__add__(other)

    def __sub__(self, other: object) -> "_MiniTensor":
        return _MiniTensor(self.shape, value=self.value - self._scalar(other))

    def __rsub__(self, other: object) -> "_MiniTensor":
        return _MiniTensor(self.shape, value=self._scalar(other) - self.value)

    def __mul__(self, other: object) -> "_MiniTensor":
        return _MiniTensor(self.shape, value=self.value * self._scalar(other))

    def __rmul__(self, other: object) -> "_MiniTensor":
        return self.__mul__(other)

    def __truediv__(self, other: object) -> "_MiniTensor":
        return _MiniTensor(self.shape, value=self.value / self._scalar(other))


class _FakeNoGrad:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


class _FakeGenerator:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.seed = 0

    def manual_seed(self, seed: int) -> None:
        self.seed = seed


def _fake_stage3_arange(*args: int, **_kw: object) -> _MiniTensor:
    vals = list(range(*args))
    return _MiniTensor((len(vals),), data=vals)


def _fake_stage3_cat(tensors: list[_MiniTensor], dim: int = 0) -> _MiniTensor:
    lists = [t.data for t in tensors if isinstance(t.data, list)]
    if len(lists) == len(tensors):
        merged = [item for lst in lists for item in lst]
        return _MiniTensor((len(merged),), data=merged)
    return _MiniTensor(tensors[0].shape, value=tensors[0].value, dtype=tensors[0].dtype)


def _make_stage3_tensor(data: object, **_kw: object) -> _MiniTensor:
    if isinstance(data, (int, float)):
        return _MiniTensor((), value=float(data), data=data)
    if isinstance(data, (list, tuple)) and data and isinstance(data[0], (list, tuple)):
        return _MiniTensor((len(data), len(data[0])), value=1.0, data=data)
    assert isinstance(data, (list, tuple))
    return _MiniTensor((len(data),), value=1.0, data=data)


def _install_fake_torch_for_stage3(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    saved_payloads: dict[bytes, dict[str, Any]] = {}
    counters = {"opt_steps": 0, "opt_loads": 0, "rng_restores": 0, "cuda_rng_restores": 0}
    rng_state_holder = {"val": _MiniTensor((4,), value=0.777)}
    cuda_rng = [_MiniTensor((2,), value=0.125), _MiniTensor((2,), value=0.875)]

    class _FakeOptimizer:
        def __init__(self, params: list[Any], **_kwargs: object) -> None:
            self.params = params

        def step(self) -> None:
            counters["opt_steps"] += 1

        def zero_grad(self) -> None:
            return None

        def state_dict(self) -> dict[str, Any]:
            return {"steps": counters["opt_steps"]}

        def load_state_dict(self, _state: dict[str, Any]) -> None:
            counters["opt_loads"] += 1

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.uint16 = "uint16"  # type: ignore[attr-defined]
    fake_torch.long = "long"  # type: ignore[attr-defined]
    fake_torch.bool = "bool"  # type: ignore[attr-defined]
    fake_torch.no_grad = _FakeNoGrad  # type: ignore[attr-defined]
    fake_torch.Generator = _FakeGenerator  # type: ignore[attr-defined]
    fake_torch.manual_seed = lambda _seed: None  # type: ignore[attr-defined]
    fake_torch.get_rng_state = lambda: rng_state_holder["val"]  # type: ignore[attr-defined]

    def _set_rng_state(state: _MiniTensor) -> None:
        assert state.device == "cpu"
        counters["rng_restores"] += 1
        rng_state_holder["val"] = state

    fake_torch.set_rng_state = _set_rng_state  # type: ignore[attr-defined]

    def _set_cuda_rng_states(states: list[_MiniTensor]) -> None:
        assert [s.value for s in states] == [0.125, 0.875]
        assert all(s.device == "cpu" for s in states)
        counters["cuda_rng_restores"] += 1

    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        device_count=lambda: len(cuda_rng),
        get_rng_state_all=cuda_rng.copy,
        set_rng_state_all=_set_cuda_rng_states,
    )
    fake_torch.empty = lambda shape, **_kw: _MiniTensor(tuple(shape))  # type: ignore[attr-defined]
    fake_torch.frombuffer = lambda buf, **_kw: _MiniTensor((len(buf) // 2,))  # type: ignore[attr-defined]

    def _fake_save(obj: dict[str, Any], path: Path) -> None:
        key = str(len(saved_payloads)).encode()
        path.write_bytes(key)
        saved_payloads[key] = obj

    def _fake_load(
        path: Path | IO[bytes], map_location: str = "cpu", **_kw: object
    ) -> dict[str, Any]:
        key = path.read_bytes() if isinstance(path, Path) else path.read()
        loaded = dict(saved_payloads[key])
        if isinstance(loaded.get("rng_state"), _MiniTensor):
            loaded["rng_state"] = loaded["rng_state"].to(device=map_location)
        return loaded

    fake_torch.arange = _fake_stage3_arange  # type: ignore[attr-defined]
    fake_torch.cat = _fake_stage3_cat  # type: ignore[attr-defined]
    fake_torch.tensor = _make_stage3_tensor  # type: ignore[attr-defined]
    fake_torch.save = _fake_save  # type: ignore[attr-defined]
    fake_torch.load = _fake_load  # type: ignore[attr-defined]

    fake_functional = types.SimpleNamespace(
        softmax=lambda x, **_kw: _MiniTensor(x.shape, value=0.2),
        cross_entropy=lambda logits, _targets, **_kw: _MiniTensor((logits.shape[0],), value=0.5),
        binary_cross_entropy_with_logits=lambda logits, _targets, **_kw: _MiniTensor(
            logits.shape, value=0.1
        ),
    )
    fake_utils = types.SimpleNamespace(clip_grad_norm_=lambda _params, _max_norm, **_kw: 1.0)
    fake_torch.nn = types.SimpleNamespace(functional=fake_functional, utils=fake_utils)  # type: ignore[attr-defined]
    fake_torch.optim = types.SimpleNamespace(AdamW=_FakeOptimizer)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return {"saved": saved_payloads, "counters": counters}


class _FakeDrafter:
    def __init__(self, config: GlmDrafterConfig) -> None:
        self.config = config
        # Simulate stateful construction RNG whose draw count depends on fc width_units.
        init_rng = random.Random(12345)  # noqa: S311
        width_units = config.feature_set.total_width_units
        fc_val = [init_rng.uniform(-0.02, 0.02) for _ in range(width_units)][-1]
        trunk_val = init_rng.uniform(-0.02, 0.02)
        self.initial_trunk_value = trunk_val
        self.fc = types.SimpleNamespace(
            weight=_MiniTensor(
                (config.hidden_size, width_units * config.hidden_size),
                value=fc_val,
                requires_grad=True,
                dtype="bfloat16",
            )
        )
        self.trunk_param = _MiniTensor(
            (config.hidden_size, 4), value=trunk_val, requires_grad=True, dtype="bfloat16"
        )
        self.teacher_norm = types.SimpleNamespace(
            parameters=lambda: [_MiniTensor((config.hidden_size,), requires_grad=False)]
        )
        self.to_calls: list[tuple[object, object]] = []
        self.forward_calls: list[dict[str, Any]] = []
        self.teacher_slices: list[tuple[int, int] | None] = []
        self.model_loads = 0

    def to(self, device: object = None, dtype: object = None) -> "_FakeDrafter":
        self.to_calls.append((device, dtype))
        return self

    def train(self) -> None:
        return None

    def eval(self) -> None:
        return None

    def parameters(self) -> list[_MiniTensor]:
        return [self.fc.weight, self.trunk_param]

    def named_parameters(self) -> list[tuple[str, _MiniTensor]]:
        return [("fc.weight", self.fc.weight), ("layers.0.weight", self.trunk_param)]

    def state_dict(self) -> dict[str, str]:
        return {"ok": "1"}

    def load_state_dict(self, _state: dict[str, Any]) -> None:
        self.model_loads += 1

    def compute_teacher_logits(self, raw_m45: _MiniTensor) -> _MiniTensor:
        assert raw_m45.dtype == "bfloat16"
        self.teacher_slices.append(raw_m45.slice_bounds)
        return _MiniTensor((raw_m45.shape[0], raw_m45.shape[1], 16), value=0.3)

    def __call__(
        self,
        *,
        draft_token_ids: _MiniTensor,
        context_features: _MiniTensor,
        position_ids: _MiniTensor,
        attention_mask: _MiniTensor,
        prev_token_ids: _MiniTensor,
    ) -> dict[str, _MiniTensor]:
        assert context_features.dtype == "bfloat16"
        self.forward_calls.append(
            {
                "draft_token_ids": draft_token_ids.data,
                "position_ids": position_ids.data,
                "attention_mask": attention_mask.data,
                "prev_token_ids": prev_token_ids.data,
            }
        )
        bsz, block_size = draft_token_ids.shape
        return {
            "logits": _MiniTensor((bsz, block_size, 16), value=0.2),
            "confidence_logits": _MiniTensor((bsz, block_size), value=0.1),
        }


def _build_stage3_test_cache(cache_dir: Path, seq_len: int) -> None:
    all_decoders = sorted(
        set(CANONICAL_ARMS["G"].decoder_indices) | set(CANONICAL_ARMS["H"].decoder_indices)
    )
    manifest = CacheManifestV3(
        version=3,
        target_revision="46a050be",
        slots=tuple(FeatureSlot(idx, "raw_mean") for idx in all_decoders),
        teacher_slot_id="M45",
        hidden_size=HIDDEN_SIZE,
        dtype="bfloat16",
        metadata={"tier": "b"},
    )
    vec_bytes = b"\x00\x3f" * (seq_len * HIDDEN_SIZE * (BF16_ELEMENT_BYTES // 2))
    slot_payloads = {slot.slot_id: vec_bytes for slot in manifest.slots}
    writer = FeatureCacheWriter(cache_dir, manifest, max_shard_bytes=1024 * 1024 * 64)
    for split, count in (("train", 3), ("val", 1)):
        for idx in range(count):
            writer.write_sample(
                record_id=f"code_fam{idx}:{split}",
                family=f"code_fam{idx}",
                split=split,
                token_ids=tuple(range(10, 10 + seq_len)),
                attention_mask=(1,) * seq_len,
                loss_mask=(0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
                slot_payloads=slot_payloads,
                teacher_bytes=vec_bytes,
            )
    writer.close()


def test_execute_stage3_train_and_offline_eval_end_to_end_with_mocked_torch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _MiniTensor.backward_calls = 0
    torch_state = _install_fake_torch_for_stage3(monkeypatch)
    arm_g, arm_h, seq_len = CANONICAL_ARMS["G"], CANONICAL_ARMS["H"], 12
    cache_dir = tmp_path / "cache"
    _build_stage3_test_cache(cache_dir, seq_len)

    def _fake_load_frozen(_dir: Path, _idx: Path, **_kw: object) -> dict[str, Any]:
        return {
            "model.language_model.embed_tokens.weight": _MiniTensor((16, HIDDEN_SIZE)),
            "lm_head.weight": _MiniTensor((16, HIDDEN_SIZE)),
            "model.language_model.norm.weight": _MiniTensor((HIDDEN_SIZE,)),
        }

    commits = 0

    class FakeVol:
        def commit(self) -> None:
            nonlocal commits
            commits += 1

    created_drafters: list[_FakeDrafter] = []

    def _make_drafter(cfg: GlmDrafterConfig, _frozen: object) -> _FakeDrafter:
        d = _FakeDrafter(cfg)
        created_drafters.append(d)
        return d

    read_indices: list[int] = []
    orig_read = FeatureCacheReader.read_sample

    def _spy_read(self: FeatureCacheReader, sample_index: int) -> object:
        read_indices.append(sample_index)
        return orig_read(self, sample_index)

    monkeypatch.setattr(stage3_mod, "load_frozen_target_tensors", _fake_load_frozen)
    monkeypatch.setattr(stage3_mod, "build_glm_dspark_drafter", _make_drafter)
    monkeypatch.setattr(stage3_mod, "_EXPERIMENT_VOLUME", FakeVol())
    monkeypatch.setattr(FeatureCacheReader, "read_sample", _spy_read)

    checkpoints_root = tmp_path / "checkpoints"
    # total_tokens=10 consumes the 2 blocks of sample 0 (8 + 2 valid tokens); samples 1..2 unread!
    train_g = stage3_mod._execute_stage3_train_arm(
        arm_name="G",
        serialized_slots=serialize_feature_set(arm_g),
        cache_dir=str(cache_dir),
        checkpoints_root=str(checkpoints_root),
        model_path=str(tmp_path / "target_model"),
        run_id="stage3_train_G",
        batch_size=1,
        grad_accum_steps=2,
        total_tokens=10,
        verify_resume=True,
    )
    assert read_indices == [0]  # Lazy streaming: never materialized samples 1..3!
    assert train_g["resume_verified"] is True
    assert (checkpoints_root / "G" / RESUME_METADATA_FILENAME).is_file()
    assert torch_state["counters"]["opt_steps"] == 1
    assert _MiniTensor.backward_calls == 2  # O(1) VRAM: backward called once per block!
    assert torch_state["counters"]["opt_loads"] == 1
    assert torch_state["counters"]["rng_restores"] == 1
    assert torch_state["counters"]["cuda_rng_restores"] == 1
    assert created_drafters[0].model_loads == 1
    assert created_drafters[0].to_calls == [("cuda", "bfloat16")]

    # Verify exact 1-token anchor/target/teacher/RoPE alignment for first block (pos=2 -> a=1):
    first_fwd = created_drafters[0].forward_calls[0]
    assert first_fwd["draft_token_ids"][0][0] == 11  # token_ids[a=1] == 11
    assert first_fwd["prev_token_ids"][0] == (11, 12, 13, 14, 15, 16, 17, 18)
    assert first_fwd["position_ids"] == [*range(seq_len), *range(1, 9)]  # RoPE [0..11, 1..8]
    assert created_drafters[0].teacher_slices[0] == (1, 9)  # teacher_m45[a : a+8]
    assert first_fwd["attention_mask"][0][:4] == (True, False, False, False)  # t < a=1 visible

    # Cross-width shared init check: width-3 Arm G vs width-6 Arm H diverge at construction
    # but converge to bit-identical trunk hashes under _apply_matched_shared_init!
    train_h = stage3_mod._execute_stage3_train_arm(
        arm_name="H",
        serialized_slots=serialize_feature_set(arm_h),
        cache_dir=str(cache_dir),
        checkpoints_root=str(checkpoints_root),
        model_path=str(tmp_path / "target_model"),
        run_id="stage3_train_H",
        batch_size=1,
        grad_accum_steps=1,
        total_tokens=8,
        verify_resume=False,
    )
    assert created_drafters[0].initial_trunk_value != created_drafters[1].initial_trunk_value
    assert_matched_shared_init(
        train_g["trunk_hashes"],
        train_h["trunk_hashes"],
        train_g["fc_block_hashes"],
        train_h["fc_block_hashes"],
    )

    # Offline eval on val split also casts drafter to bfloat16 and aligns anchor/teacher.
    eval_result = stage3_mod._execute_stage3_offline_eval_arm(
        arm_name="G",
        serialized_slots=serialize_feature_set(arm_g),
        cache_dir=str(cache_dir),
        checkpoints_root=str(checkpoints_root),
        model_path=str(tmp_path / "target_model"),
        run_id="stage3_eval_G",
        split="val",
    )
    assert created_drafters[-1].to_calls == [("cuda", "bfloat16")]
    assert eval_result["report"]["eligible_anchor_count"] == 1
    assert eval_result["report"]["s_tau"] > 1.0
    assert commits == 3


def test_modal_registration_uses_stage3_gpu_and_read_only_weights_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered_functions: list[dict[str, Any]] = []
    registered_entrypoints: list[str] = []

    class FakeApp:
        def __init__(self, name: str) -> None:
            self.name = name

        def function(self, **kwargs: object) -> Callable[[Any], Any]:
            registered_functions.append(kwargs)
            return lambda fn: fn

        def local_entrypoint(self, *, name: str) -> Callable[[Any], Any]:
            registered_entrypoints.append(name)
            return lambda fn: fn

    class FakeImage:
        def apt_install(self, *_pkgs: str) -> "FakeImage":
            return self

        def pip_install_from_requirements(self, _path: str) -> "FakeImage":
            return self

        def run_commands(self, *_cmds: str) -> "FakeImage":
            return self

        def add_local_python_source(self, *_mods: str) -> "FakeImage":
            return self

    class FakeVolume:
        def __init__(self, name: str, kwargs: dict[str, Any]) -> None:
            self.name = name
            self.kwargs = kwargs
            self.is_read_only = False

        def read_only(self) -> "FakeVolume":
            self.is_read_only = True
            return self

    fake_modal = types.ModuleType("modal")
    fake_modal.App = FakeApp  # type: ignore[attr-defined]
    fake_modal.Image = types.SimpleNamespace(from_registry=lambda *_a, **_kw: FakeImage())  # type: ignore[attr-defined]
    fake_modal.Volume = types.SimpleNamespace(from_name=lambda n, **kw: FakeVolume(n, kw))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    reloaded = importlib.reload(stage3_mod)
    try:
        assert reloaded.app is not None
        assert len(registered_functions) == 2
        assert all(cfg["gpu"] == "H100:1" for cfg in registered_functions)
        assert registered_functions[0]["volumes"]["/weights"].is_read_only is True
        assert registered_functions[0]["volumes"]["/experiment"].kwargs["version"] == 2
        assert registered_entrypoints == [
            "run_stage3_arm",
            "run_stage3_parallel_arms",
            "run_stage3_parallel_offline_eval",
        ]
    finally:
        monkeypatch.delitem(sys.modules, "modal", raising=False)
        importlib.reload(stage3_mod)
