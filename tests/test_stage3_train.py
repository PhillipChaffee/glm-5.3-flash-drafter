import importlib
import inspect
import json
import math
import sys
import types
import typing
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
    FeatureCacheWriter,
)
from glm_flash_drafter.features import CANONICAL_ARMS, HIDDEN_SIZE, FeatureSlot
from glm_flash_drafter.offline_eval import AnchorEvalRecord, summarize_offline_arm
from glm_flash_drafter.trainer import RESUME_METADATA_FILENAME
from gpu.modal_workers.stage3_train import (
    CHECKPOINT_WEIGHTS_FILENAME,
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
        self.calls: list[dict[str, Any]] = []

    def with_options(self, *, timeout: int) -> "_FakeModalHandle":
        self.timeouts.append(timeout)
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
    """Minimal mock tensor supporting the Stage 3 train & offline-eval tensor ops."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        value: float = 0.25,
        requires_grad: bool = False,
    ) -> None:
        self.shape = shape
        self.value = value
        self.requires_grad = requires_grad
        self.device = "cpu"
        self.dtype = "float32"

    def to(self, *_args: object, **_kwargs: object) -> "_MiniTensor":
        return self

    def detach(self) -> "_MiniTensor":
        return self

    def contiguous(self) -> "_MiniTensor":
        return self

    def clone(self) -> "_MiniTensor":
        return _MiniTensor(self.shape, value=self.value, requires_grad=self.requires_grad)

    def view(self, *_args: object) -> "_MiniTensor":
        return self

    def reshape(self, *shape: object) -> "_MiniTensor":
        raw = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        return _MiniTensor(tuple(int(str(d)) for d in raw), value=self.value)

    def permute(self, *dims: int) -> "_MiniTensor":
        return _MiniTensor(tuple(self.shape[d] for d in dims), value=self.value)

    def unsqueeze(self, dim: int) -> "_MiniTensor":
        dims = list(self.shape)
        dims.insert(dim if dim >= 0 else len(dims) + dim + 1, 1)
        return _MiniTensor(tuple(dims), value=self.value)

    def squeeze(self, dim: int) -> "_MiniTensor":
        dims = list(self.shape)
        if dims and dims[dim] == 1:
            dims.pop(dim)
        return _MiniTensor(tuple(dims), value=self.value)

    def expand(self, *sizes: int) -> "_MiniTensor":
        out = tuple(orig if sz == -1 else sz for orig, sz in zip(self.shape, sizes, strict=True))
        return _MiniTensor(out, value=self.value)

    def normal_(self, **_kwargs: object) -> "_MiniTensor":
        return self

    def copy_(self, _other: object) -> "_MiniTensor":
        return self

    def numpy(self) -> "_MiniTensor":
        return self

    def tobytes(self) -> bytes:
        return f"{self.shape}:{self.value}".encode()

    def item(self) -> float:
        return float(self.value)

    def tolist(self) -> list[float]:
        length = self.shape[-1] if self.shape else 1
        return [float(self.value)] * length

    def abs(self) -> "_MiniTensor":
        return _MiniTensor(self.shape, value=abs(self.value))

    def clamp(self, lo: float, hi: float) -> "_MiniTensor":
        return _MiniTensor(self.shape, value=max(lo, min(hi, self.value)))

    def sum(self, dim: int | None = None) -> "_MiniTensor":
        if dim is None:
            return _MiniTensor((), value=self.value)
        dims = list(self.shape)
        dims.pop(dim)
        return _MiniTensor(tuple(dims), value=self.value)

    def backward(self) -> None:
        return None

    def __getitem__(self, idx: object) -> "_MiniTensor":
        if isinstance(idx, tuple) and len(idx) == 2 and isinstance(idx[1], slice):
            start = idx[1].start or 0
            stop = idx[1].stop or self.shape[1]
            return _MiniTensor((self.shape[0], stop - start), value=self.value)
        if isinstance(idx, tuple) and len(idx) == 3 and isinstance(idx[1], slice):
            start = idx[1].start or 0
            stop = idx[1].stop or self.shape[1]
            return _MiniTensor((self.shape[0], stop - start, self.shape[2]), value=self.value)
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


def _install_fake_torch_for_stage3(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    saved_payloads: dict[Path, dict[str, Any]] = {}
    optimizer_steps = 0

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    class _Generator:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> None:
            self.seed = seed

    class _FakeOptimizer:
        def __init__(self, params: list[Any], **_kwargs: object) -> None:
            self.params = params

        def step(self) -> None:
            nonlocal optimizer_steps
            optimizer_steps += 1

        def zero_grad(self) -> None:
            return None

        def state_dict(self) -> dict[str, Any]:
            return {"steps": optimizer_steps}

        def load_state_dict(self, _state: dict[str, Any]) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.uint16 = "uint16"  # type: ignore[attr-defined]
    fake_torch.long = "long"  # type: ignore[attr-defined]
    fake_torch.bool = "bool"  # type: ignore[attr-defined]
    fake_torch.no_grad = _NoGrad  # type: ignore[attr-defined]
    fake_torch.Generator = _Generator  # type: ignore[attr-defined]
    fake_torch.manual_seed = lambda _seed: None  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.empty = lambda shape, **_kw: _MiniTensor(tuple(shape))  # type: ignore[attr-defined]
    fake_torch.frombuffer = lambda buf, **_kw: _MiniTensor((len(buf) // 2,))  # type: ignore[attr-defined]
    fake_torch.arange = lambda n, **_kw: _MiniTensor((int(n),))  # type: ignore[attr-defined]

    def _fake_cat(tensors: list[_MiniTensor], dim: int = 0) -> _MiniTensor:
        return tensors[0]

    fake_torch.cat = _fake_cat  # type: ignore[attr-defined]

    def _make_tensor(data: object, **_kw: object) -> _MiniTensor:
        if isinstance(data, (int, float)):
            return _MiniTensor((), value=float(data))
        if isinstance(data, (list, tuple)) and data and isinstance(data[0], (list, tuple)):
            return _MiniTensor((len(data), len(data[0])), value=1.0)
        assert isinstance(data, (list, tuple))
        return _MiniTensor((len(data),), value=1.0)

    def _fake_save(obj: dict[str, Any], path: Path) -> None:
        saved_payloads[Path(path)] = obj
        Path(path).write_bytes(b"ckpt")

    fake_torch.tensor = _make_tensor  # type: ignore[attr-defined]
    fake_torch.save = _fake_save  # type: ignore[attr-defined]
    fake_torch.load = lambda path, **_kw: saved_payloads[Path(path)]  # type: ignore[attr-defined]

    def _fake_softmax(x: _MiniTensor, dim: int = -1) -> _MiniTensor:
        return _MiniTensor(x.shape, value=0.2)

    def _fake_ce(
        logits: _MiniTensor, _targets: _MiniTensor, reduction: str = "none"
    ) -> _MiniTensor:
        return _MiniTensor((logits.shape[0],), value=0.5)

    def _fake_bce(
        logits: _MiniTensor, _targets: _MiniTensor, reduction: str = "none"
    ) -> _MiniTensor:
        return _MiniTensor(logits.shape, value=0.1)

    fake_functional = types.SimpleNamespace(
        softmax=_fake_softmax,
        cross_entropy=_fake_ce,
        binary_cross_entropy_with_logits=_fake_bce,
    )
    fake_utils = types.SimpleNamespace(clip_grad_norm_=lambda _params, _max_norm: 1.0)
    fake_torch.nn = types.SimpleNamespace(functional=fake_functional, utils=fake_utils)  # type: ignore[attr-defined]
    fake_torch.optim = types.SimpleNamespace(AdamW=_FakeOptimizer)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return {"saved": saved_payloads, "steps": lambda: optimizer_steps}


class _FakeDrafter:
    def __init__(self, config: GlmDrafterConfig) -> None:
        self.config = config
        self.fc = types.SimpleNamespace(
            weight=_MiniTensor(
                (
                    config.hidden_size,
                    config.feature_set.total_width_units * config.hidden_size,
                ),
                requires_grad=True,
            )
        )
        self.trunk_param = _MiniTensor((config.hidden_size,), requires_grad=True)
        self.teacher_norm = types.SimpleNamespace(
            parameters=lambda: [_MiniTensor((config.hidden_size,), requires_grad=False)]
        )

    def to(self, _device: str) -> "_FakeDrafter":
        return self

    def train(self) -> None:
        return None

    def eval(self) -> None:
        return None

    def parameters(self) -> list[_MiniTensor]:
        return [self.fc.weight, self.trunk_param]

    def named_parameters(self) -> list[tuple[str, _MiniTensor]]:
        return [
            ("fc.weight", self.fc.weight),
            ("layers.0.weight", self.trunk_param),
        ]

    def state_dict(self) -> dict[str, str]:
        return {"ok": "1"}

    def load_state_dict(self, _state: dict[str, Any]) -> None:
        return None

    def compute_teacher_logits(self, raw_m45: _MiniTensor) -> _MiniTensor:
        return _MiniTensor((raw_m45.shape[0], raw_m45.shape[1], 16), value=0.3)

    def __call__(
        self, *, draft_token_ids: _MiniTensor, **_kwargs: object
    ) -> dict[str, _MiniTensor]:
        bsz, block_size = draft_token_ids.shape
        return {
            "logits": _MiniTensor((bsz, block_size, 16), value=0.2),
            "confidence_logits": _MiniTensor((bsz, block_size), value=0.1),
        }


def test_execute_stage3_train_and_offline_eval_end_to_end_with_mocked_torch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_state = _install_fake_torch_for_stage3(monkeypatch)
    arm_g = CANONICAL_ARMS["G"]
    cache_dir = tmp_path / "cache"
    manifest = CacheManifestV3(
        version=3,
        target_revision="46a050be",
        slots=tuple(FeatureSlot(idx, "raw_mean") for idx in (41, 42, 43)),
        teacher_slot_id="M45",
        hidden_size=HIDDEN_SIZE,
        dtype="bfloat16",
        metadata={"tier": "b"},
    )
    seq_len = 12
    vec_bytes = b"\x00\x3f" * (seq_len * HIDDEN_SIZE * (BF16_ELEMENT_BYTES // 2))
    slot_payloads = {slot.slot_id: vec_bytes for slot in manifest.slots}
    writer = FeatureCacheWriter(cache_dir, manifest, max_shard_bytes=1024 * 1024 * 64)
    for split in ("train", "val"):
        writer.write_sample(
            record_id=f"code_fam0:{split}",
            family="code_fam0",
            split=split,
            token_ids=tuple(range(10, 10 + seq_len)),
            attention_mask=(1,) * seq_len,
            loss_mask=(0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
            slot_payloads=slot_payloads,
            teacher_bytes=vec_bytes,
        )
    writer.close()

    frozen_calls: list[Path] = []

    def _fake_load_frozen(model_dir: Path, shard_index_path: Path, **_kw: object) -> dict[str, Any]:
        frozen_calls.append(shard_index_path)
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

    monkeypatch.setattr(stage3_mod, "load_frozen_target_tensors", _fake_load_frozen)
    monkeypatch.setattr(
        stage3_mod, "build_glm_dspark_drafter", lambda cfg, _frozen: _FakeDrafter(cfg)
    )
    monkeypatch.setattr(stage3_mod, "_EXPERIMENT_VOLUME", FakeVol())

    checkpoints_root = tmp_path / "checkpoints"
    train_result = stage3_mod._execute_stage3_train_arm(
        arm_name="G",
        serialized_slots=serialize_feature_set(arm_g),
        cache_dir=str(cache_dir),
        checkpoints_root=str(checkpoints_root),
        model_path=str(tmp_path / "target_model"),
        run_id="stage3_train_G",
        total_tokens=16,
        grad_accum_steps=1,
        verify_resume=True,
    )
    assert train_result["arm_name"] == "G"
    assert train_result["resume_verified"] is True
    assert train_result["teacher_norm_frozen"] is True
    assert train_result["step"] >= 1
    assert torch_state["steps"]() >= 1
    assert (checkpoints_root / "G" / RESUME_METADATA_FILENAME).is_file()
    assert (checkpoints_root / "G" / CHECKPOINT_WEIGHTS_FILENAME).is_file()
    assert commits == 1
    assert frozen_calls[0].name == "model.safetensors.index.json"

    eval_result = stage3_mod._execute_stage3_offline_eval_arm(
        arm_name="G",
        serialized_slots=serialize_feature_set(arm_g),
        cache_dir=str(cache_dir),
        checkpoints_root=str(checkpoints_root),
        model_path=str(tmp_path / "target_model"),
        run_id="stage3_eval_G",
        split="val",
    )
    assert eval_result["arm_name"] == "G"
    assert eval_result["report"]["eligible_anchor_count"] == 1
    assert eval_result["report"]["s_tau"] > 1.0
    assert commits == 2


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
    fake_modal.Image = types.SimpleNamespace(debian_slim=lambda **_kw: FakeImage())  # type: ignore[attr-defined]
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
