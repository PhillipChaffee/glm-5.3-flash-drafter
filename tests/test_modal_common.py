import inspect
import json
import math
import sys
import threading
import time
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import gpu.modal_workers.stage1_capture as stage1_mod
from glm_flash_drafter.budget import (
    DEFAULT_EXPERIMENT_ID,
    BudgetCapExceededError,
    BudgetLedger,
    GateLedger,
)
from glm_flash_drafter.features import HIDDEN_SIZE, NUM_DECODER_LAYERS, build_capture_pool_plan
from glm_flash_drafter.regeneration import (
    GenerationRecipe,
    RegenerationJournal,
    TurnAttemptRecord,
    assign_prompt_family_splits,
)
from gpu.modal_workers.common import (
    DEFAULT_TARGET_MODEL_PATH,
    EXPERIMENT_VOLUME_NAME,
    GPU_REQUIREMENTS_PATH,
    WEIGHTS_VOLUME_NAME,
    RunReceipt,
    build_modal_image,
    build_run_receipt,
    directory_size_gib,
    execute_budgeted_wave,
    get_experiment_volume,
    get_weights_volume,
)
from gpu.modal_workers.stage1_capture import (
    build_cache_manifest_from_plan,
    build_tier_b_capture_pool_plan,
    run_gate0_parity,
    run_stage1a_regen,
    run_stage1b_capture,
)


def test_storage_receipt_counts_a_hardlinked_milestone_only_once(tmp_path: Path) -> None:
    weights = tmp_path / "checkpoint.pt"
    weights.write_bytes(b"verified weights")
    endpoint = tmp_path / "milestones" / "3"
    endpoint.mkdir(parents=True)
    (endpoint / weights.name).hardlink_to(weights)
    meta = endpoint / "resume_metadata.json"
    meta.write_bytes(b"{}")
    assert directory_size_gib(tmp_path) == (weights.stat().st_size + meta.stat().st_size) / 1024**3


def test_execute_budgeted_wave_reserves_atomically_and_commits_receipts(tmp_path: Path) -> None:
    assert EXPERIMENT_VOLUME_NAME == "glm53-layer-stream-exp1-cache"
    assert WEIGHTS_VOLUME_NAME == "glm-serve-weights"
    assert DEFAULT_TARGET_MODEL_PATH == "/weights/weights/target"
    ledger = BudgetLedger(tmp_path / "budget.json", DEFAULT_EXPERIMENT_ID, initial_cap_usd=100.0)

    def fake_dispatch(run_id: str, timeout_s: int) -> RunReceipt:
        assert timeout_s > 0
        return RunReceipt(run_id, 600.0, 1.5, 0.2, 10.0)

    receipts = execute_budgeted_wave(ledger, "stage_2", [("p1", 10.0), ("p2", 10.0)], fake_dispatch)
    assert len(receipts) == 2
    assert [receipt.run_id for receipt in receipts] == ["p1", "p2"]
    assert ledger.summary().reserved_usd == 0.0
    assert ledger.summary().spent_usd > 3.0
    assert math.isclose(ledger.summary().storage_gib, 20.0)


def test_execute_budgeted_wave_rejects_over_cap_with_zero_reservations(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "budget.json", DEFAULT_EXPERIMENT_ID, initial_cap_usd=15.0)
    called: list[str] = []

    def fake_dispatch(run_id: str, timeout_s: int) -> RunReceipt:
        called.append(run_id)
        return RunReceipt(run_id, 60.0, 1.0, 0.1, 0.0)

    with pytest.raises(BudgetCapExceededError):
        execute_budgeted_wave(ledger, "stage_2", [("p1", 10.0), ("p2", 10.0)], fake_dispatch)
    assert called == []
    assert ledger.summary().reserved_usd == 0.0


def test_execute_budgeted_wave_heterogeneous_is_atomic_on_existing_run_ids(
    tmp_path: Path,
) -> None:
    ledger = BudgetLedger(tmp_path / "budget.json", DEFAULT_EXPERIMENT_ID, initial_cap_usd=100.0)
    ledger.reserve_run("taken", "stage_2", 10.0, experiment_id=DEFAULT_EXPERIMENT_ID)

    with pytest.raises(ValueError, match="already reserved"):
        execute_budgeted_wave(
            ledger,
            "stage_2",
            [("fresh", 15.0), ("taken", 25.0)],
            lambda r, _t: RunReceipt(r, 10.0, 0.1, 0.0),
        )
    # "fresh" must NOT have been partially reserved.
    assert ledger.summary().active_reservations == 1
    assert math.isclose(ledger.summary().reserved_usd, 10.0)

    ledger.record_actual("taken", 10.0, 0.5, 0.0, 0.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    with pytest.raises(ValueError, match="already been completed"):
        execute_budgeted_wave(
            ledger,
            "stage_2",
            [("fresh2", 12.0), ("taken", 22.0)],
            lambda r, _t: RunReceipt(r, 10.0, 0.1, 0.0),
        )
    assert ledger.summary().active_reservations == 0


def test_execute_budgeted_wave_supports_heterogeneous_estimates(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "budget.json", DEFAULT_EXPERIMENT_ID, initial_cap_usd=100.0)
    seen_timeouts: dict[str, int] = {}

    def fake_dispatch(run_id: str, timeout_s: int) -> RunReceipt:
        seen_timeouts[run_id] = timeout_s
        return RunReceipt(run_id, 300.0, 2.0, 0.5, 5.0)

    receipts = execute_budgeted_wave(
        ledger,
        "stage_2",
        [("small", 10.0), ("large", 30.0)],
        fake_dispatch,
    )
    assert [receipt.run_id for receipt in receipts] == ["small", "large"]
    assert seen_timeouts["large"] > seen_timeouts["small"]
    assert ledger.summary().reserved_usd == 0.0
    assert math.isclose(ledger.summary().spent_usd, 5.0)


def test_execute_budgeted_wave_commits_completed_receipts_when_one_run_fails(
    tmp_path: Path,
) -> None:
    ledger = BudgetLedger(tmp_path / "budget.json", DEFAULT_EXPERIMENT_ID, initial_cap_usd=100.0)

    def flaky_dispatch(run_id: str, timeout_s: int) -> RunReceipt:
        assert timeout_s > 0
        if run_id == "bad":
            raise RuntimeError("simulated container crash")
        return RunReceipt(run_id, 120.0, 1.25, 0.25, 4.0)

    with pytest.raises(RuntimeError, match="simulated container crash"):
        execute_budgeted_wave(
            ledger,
            "stage_2",
            [("good", 10.0), ("bad", 10.0)],
            flaky_dispatch,
        )

    reloaded = BudgetLedger(tmp_path / "budget.json", DEFAULT_EXPERIMENT_ID)
    summary = reloaded.summary()
    assert summary.completed_runs == 1
    assert math.isclose(summary.spent_usd, 1.5)
    assert math.isclose(summary.storage_gib, 4.0)
    assert summary.active_reservations == 1
    assert math.isclose(summary.reserved_usd, 10.0)


def test_execute_budgeted_wave_validates_inputs_and_receipt_identity(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "budget.json", DEFAULT_EXPERIMENT_ID, initial_cap_usd=100.0)

    with pytest.raises(ValueError, match="run_specs"):
        execute_budgeted_wave(ledger, "stage_2", [], lambda r, _t: RunReceipt(r, 1.0, 0.0, 0.0))

    with pytest.raises(ValueError, match="run_id mismatch"):
        execute_budgeted_wave(
            ledger,
            "stage_2",
            [("expected_id", 10.0)],
            lambda _r, _t: RunReceipt("wrong_id", 1.0, 0.1, 0.0),
        )


def test_build_run_receipt_uses_stage_topology_rates() -> None:
    receipt = build_run_receipt(
        "stage_1a",
        "gate0",
        3600.0,
        cpu_cores=8,
        ram_gib=64.0,
        incremental_volume_gib=12.5,
    )
    assert receipt.run_id == "gate0"
    assert math.isclose(receipt.gpu_usd, 18.1584, rel_tol=1e-6)
    assert math.isclose(receipt.cpu_ram_usd, 8 * 0.04716 + 64.0 * 0.007992, rel_tol=1e-6)
    assert math.isclose(receipt.incremental_volume_gib, 12.5)


def test_modal_image_and_volume_helpers_use_v2_and_glm_serve_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, Any] = {}

    class FakeImage:
        def apt_install(self, *packages: str) -> "FakeImage":
            calls["apt_install"] = packages
            return self

        def pip_install_from_requirements(self, path: str) -> "FakeImage":
            calls["requirements_path"] = path
            return self

        def run_commands(self, *commands: str) -> "FakeImage":
            calls["run_commands"] = commands
            return self

        def add_local_python_source(self, *modules: str) -> "FakeImage":
            calls["python_sources"] = modules
            return self

    class FakeImageNamespace:
        @staticmethod
        def from_registry(tag: str, *, add_python: str) -> FakeImage:
            calls["registry_tag"] = tag
            calls["python_version"] = add_python
            return FakeImage()

    class FakeVolumeHandle:
        def __init__(self, name: str, kwargs: dict[str, object]) -> None:
            self.name = name
            self.kwargs = kwargs
            self.is_read_only = False

        def read_only(self) -> "FakeVolumeHandle":
            self.is_read_only = True
            return self

    class FakeVolumeNamespace:
        @staticmethod
        def from_name(name: str, **kwargs: object) -> FakeVolumeHandle:
            return FakeVolumeHandle(name, kwargs)

    fake_modal = types.ModuleType("modal")
    fake_modal.Image = FakeImageNamespace  # type: ignore[attr-defined]
    fake_modal.Volume = FakeVolumeNamespace  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    image = build_modal_image()
    assert isinstance(image, FakeImage)
    assert calls["python_version"] == "3.12"
    assert calls["requirements_path"] == str(GPU_REQUIREMENTS_PATH)
    assert calls["python_sources"] == ("glm_flash_drafter", "gpu")

    exp_vol = get_experiment_volume()
    assert isinstance(exp_vol, FakeVolumeHandle)
    assert exp_vol.name == EXPERIMENT_VOLUME_NAME
    assert exp_vol.kwargs == {"create_if_missing": True, "version": 2}

    weights_vol = get_weights_volume()
    assert isinstance(weights_vol, FakeVolumeHandle)
    assert weights_vol.name == "glm-serve-weights"
    assert weights_vol.kwargs == {"create_if_missing": False}
    assert weights_vol.is_read_only is True


def test_load_target_model_uses_glm5_conditional_generation_and_auto_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, Any] = {}

    class FakeTextConfig:
        def __init__(self) -> None:
            self.layer_types = ["linear_attention", "deepseek_sparse_attention"]

    class FakeConfig:
        def __init__(self) -> None:
            self.text_config = FakeTextConfig()

    class FakeModel:
        def __init__(self) -> None:
            self.eval_called = False

        def eval(self) -> None:
            self.eval_called = True

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(model_path: str, **kwargs: object) -> FakeConfig:
            observed["config_path"] = model_path
            observed["config_kwargs"] = kwargs
            return FakeConfig()

    class FakeGlm5Model:
        @staticmethod
        def from_pretrained(model_path: str, **kwargs: object) -> FakeModel:
            observed["model_path"] = model_path
            observed["model_kwargs"] = kwargs
            return FakeModel()

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_path: str) -> str:
            observed["tokenizer_path"] = model_path
            return "fake-tokenizer"

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoConfig = FakeAutoConfig  # type: ignore[attr-defined]
    fake_transformers.Glm5NextForConditionalGeneration = FakeGlm5Model  # type: ignore[attr-defined]
    fake_transformers.AutoTokenizer = FakeAutoTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    model, tokenizer = stage1_mod._load_target_model(DEFAULT_TARGET_MODEL_PATH)
    assert model.eval_called is True
    assert tokenizer == "fake-tokenizer"
    assert observed["model_path"] == "/weights/weights/target"
    assert observed["model_kwargs"]["dtype"] == "auto"
    assert "torch_dtype" not in observed["model_kwargs"]
    config_passed = observed["model_kwargs"]["config"]
    assert config_passed.text_config.layer_types == ["linear_attention", "indexed_attention"]


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        value: float = 1.0,
        dtype: str = "torch.bfloat16",
        device: str = "cuda:0",
    ) -> None:
        self.shape = shape
        self.value = value
        self.dtype = dtype
        self.device = device

    def to(self, device: object = None, **kwargs: object) -> "_FakeTensor":
        target_device = str(kwargs.get("device", device if device is not None else self.device))
        return _FakeTensor(self.shape, value=self.value, dtype=self.dtype, device=target_device)

    def mean(self, *, dim: int) -> "_FakeTensor":
        assert dim == 2
        reduced_shape = (self.shape[0], self.shape[1], self.shape[3])
        return _FakeTensor(reduced_shape, value=self.value, dtype=self.dtype, device=self.device)

    def __sub__(self, other: "_FakeTensor") -> "_FakeTensor":
        assert self.device == other.device
        return _FakeTensor(
            self.shape,
            value=self.value - other.value,
            dtype=self.dtype,
            device=self.device,
        )

    def __abs__(self) -> "_FakeTensor":
        return _FakeTensor(
            self.shape,
            value=abs(self.value),
            dtype=self.dtype,
            device=self.device,
        )

    def max(self) -> float:
        return self.value

    def squeeze(self, _dim: int) -> "_FakeTensor":
        return _FakeTensor(self.shape[1:], value=self.value, dtype=self.dtype, device=self.device)

    def detach(self) -> "_FakeTensor":
        return self

    def contiguous(self) -> "_FakeTensor":
        return self

    def view(self, _dtype: object) -> "_FakeTensor":
        return self

    def numpy(self) -> "_FakeTensor":
        return self

    def tobytes(self) -> bytes:
        elem_count = 1
        for dim in self.shape:
            elem_count *= dim
        return b"\x00\x3f" * elem_count

    def __getitem__(self, _idx: object) -> "_FakeTensor":
        # (B, T, 4, H)[:, :, stream_idx, :] -> (B, T, H)
        return _FakeTensor(
            (self.shape[0], self.shape[1], self.shape[3]),
            value=self.value,
            dtype=self.dtype,
            device=self.device,
        )


def _install_fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "torch.bfloat16"  # type: ignore[attr-defined]
    fake_torch.uint16 = "torch.uint16"  # type: ignore[attr-defined]
    fake_torch.long = "torch.long"  # type: ignore[attr-defined]

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    fake_torch.no_grad = _NoGrad  # type: ignore[attr-defined]
    fake_torch.tensor = (  # type: ignore[attr-defined]
        lambda data, dtype=None, device="cpu": _FakeTensor(
            (len(data), len(data[0])),
            dtype=str(dtype),
            device=str(device),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "fla", types.ModuleType("fla"))
    monkeypatch.setitem(sys.modules, "causal_conv1d", types.ModuleType("causal_conv1d"))


class _FakeHookHandle:
    def __init__(
        self,
        hooks: list[Callable[[object, object, object], object]],
        fn: Callable[[object, object, object], object],
    ) -> None:
        self._hooks = hooks
        self._fn = fn

    def remove(self) -> None:
        if self._fn in self._hooks:
            self._hooks.remove(self._fn)


class _FakeDecoderLayer:
    def __init__(self) -> None:
        self.hooks: list[Callable[[object, object, object], object]] = []

    def register_forward_hook(
        self,
        hook: Callable[[object, object, object], object],
    ) -> _FakeHookHandle:
        self.hooks.append(hook)
        return _FakeHookHandle(self.hooks, hook)

    def fire(self, tensor: _FakeTensor) -> None:
        for hook in list(self.hooks):
            hook(self, (), tensor)


class _FakeLanguageModel:
    def __init__(self, embed_device: str = "cuda:0", norm_device: str = "cuda:3") -> None:
        self.layers = [_FakeDecoderLayer() for _ in range(NUM_DECODER_LAYERS)]
        self.embed_tokens = types.SimpleNamespace(weight=types.SimpleNamespace(device=embed_device))
        self.norm = _FakeNorm(norm_device)
        self.seen_input_devices: list[str] = []

    def __call__(self, *, input_ids: _FakeTensor, use_cache: bool) -> types.SimpleNamespace:
        assert use_cache is False
        self.seen_input_devices.append(input_ids.device)
        batch, seq_len = input_ids.shape
        for layer in self.layers:
            layer.fire(_FakeTensor((batch, seq_len, 4, HIDDEN_SIZE), value=2.0, device="cuda:1"))
        last_hidden = _FakeTensor(
            (batch, seq_len, HIDDEN_SIZE),
            value=2.0,
            device=self.norm.weight.device,
        )
        return types.SimpleNamespace(last_hidden_state=last_hidden)


class _FakeNorm:
    def __init__(self, device: str) -> None:
        self.weight = types.SimpleNamespace(device=device)
        self.seen_devices: list[str] = []

    def __call__(self, tensor: _FakeTensor) -> _FakeTensor:
        self.seen_devices.append(tensor.device)
        assert tensor.device == self.weight.device
        return tensor


def test_execute_gate0_parity_aligns_multigpu_devices_and_commits_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch(monkeypatch)
    fake_lm = _FakeLanguageModel(embed_device="cuda:0", norm_device="cuda:3")
    fake_model = types.SimpleNamespace(
        model=types.SimpleNamespace(language_model=fake_lm),
        device="cuda:1",
    )

    def fake_tokenizer(_text: str, *, return_tensors: str) -> dict[str, _FakeTensor]:
        assert return_tensors == "pt"
        return {"input_ids": _FakeTensor((1, 4), device="cpu")}

    commits = 0

    class FakeVol:
        def commit(self) -> None:
            nonlocal commits
            commits += 1

    monkeypatch.setattr(stage1_mod, "_load_target_model", lambda _p: (fake_model, fake_tokenizer))
    monkeypatch.setattr(stage1_mod, "_EXPERIMENT_VOLUME", FakeVol())

    result = stage1_mod._execute_gate0_parity(
        run_id="gate0_test", model_path="/weights/weights/target"
    )
    assert result["parity"]["matched"] is True
    assert result["parity"]["max_abs_diff"] == 0.0
    assert result["receipt"]["run_id"] == "gate0_test"
    assert fake_lm.seen_input_devices == ["cuda:0"]
    assert fake_lm.norm.seen_devices == ["cuda:3"]
    assert commits == 1


def test_execute_stage1a_regen_handles_attempt_cap_and_commits_volume_in_finally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_path = tmp_path / "prompts.jsonl"
    prompts_path.write_text(
        "\n".join(
            [
                json.dumps({"turn_id": "fam0:t0", "prompt_token_ids": [1, 2]}),
                json.dumps({"turn_id": "fam1:t0", "prompt_token_ids": [3, 4]}),
                json.dumps({"turn_id": "fam2:t0", "prompt_token_ids": [5, 6]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    journal_path = tmp_path / "journal.jsonl"
    commits = 0

    class FakeVol:
        def commit(self) -> None:
            nonlocal commits
            commits += 1

    @dataclass
    class FakeCompletion:
        token_ids: list[int]
        finish_reason: str = "stop"
        stop_reason: int = 154820

    class FakeLLM:
        def __init__(self, **_kwargs: object) -> None:
            self.calls = 0

        def generate(
            self, *, prompts: list[dict[str, list[int]]], sampling_params: object
        ) -> list[Any]:
            self.calls += 1
            return [
                types.SimpleNamespace(
                    prompt_token_ids=item["prompt_token_ids"],
                    outputs=[FakeCompletion(token_ids=[10, 11, 154820])],
                )
                for item in prompts
            ]

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setattr(stage1_mod, "_EXPERIMENT_VOLUME", FakeVol())

    # max_attempts=2 must stop cleanly after 2 prompts without raising ValueError.
    result = stage1_mod._execute_stage1a_regen(
        prompts_jsonl_path=str(prompts_path),
        journal_path=str(journal_path),
        max_attempts=2,
        commit_interval=1,
    )
    assert result["committed_attempts"] == 2
    assert result["accepted_turns"] == 2
    assert commits >= 2  # periodic batch commit + finally commit

    # Verify finally commit still fires when vLLM raises mid-run.
    commits_before_crash = commits

    class CrashingLLM:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def generate(self, **_kwargs: object) -> list[Any]:
            raise RuntimeError("boom")

    fake_vllm.LLM = CrashingLLM  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="boom"):
        stage1_mod._execute_stage1a_regen(
            prompts_jsonl_path=str(prompts_path),
            journal_path=str(tmp_path / "crash_journal.jsonl"),
        )
    assert commits == commits_before_crash + 1


def test_execute_stage1b_capture_assigns_family_splits_and_compact_tier_b_union(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch(monkeypatch)
    fake_lm = _FakeLanguageModel(embed_device="cuda:0", norm_device="cuda:3")
    fake_model = types.SimpleNamespace(
        model=types.SimpleNamespace(language_model=fake_lm),
        device="cuda:0",
    )
    monkeypatch.setattr(stage1_mod, "_load_target_model", lambda _p: (fake_model, None))

    journal_path = tmp_path / "journal.jsonl"
    recipe = GenerationRecipe(dataset_revision="rev1", max_attempts=20)
    journal = RegenerationJournal(journal_path, recipe)
    families = [f"fam_{i:02d}" for i in range(10)]
    for fam in families:
        journal.commit_attempt(
            TurnAttemptRecord(
                turn_id=f"{fam}:t0",
                attempt_index=0,
                prompt_token_ids=(1, 2),
                completion_token_ids=(3, 4),
                prompt_len=2,
                completion_len=2,
                finish_reason="stop",
                stop_token_id=154820,
                accounted_output_tokens=2,
            )
        )

    candidate_c_path = tmp_path / "candidate_c.json"
    candidate_c_path.write_text(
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

    plan_b = build_tier_b_capture_pool_plan(candidate_c_path)
    assert plan_b.full_stream_decoders == (11, 29, 44)
    assert 35 in plan_b.mean_only_decoders
    assert 43 in plan_b.mean_only_decoders
    assert plan_b.total_vectors_per_token < 30  # compact union, never 61

    cache_dir = tmp_path / "tier_b_cache"
    result = stage1_mod._execute_stage1b_capture(
        journal_path=str(journal_path),
        cache_dir=str(cache_dir),
        tier="b",
        candidate_c=str(candidate_c_path),
        run_id="tier_b_test",
    )
    assert result["captured_samples"] == 10
    assert result["total_vectors_per_token"] == plan_b.total_vectors_per_token

    expected_splits = assign_prompt_family_splits(families, seed=42)
    meta_lines = [
        json.loads(line)
        for line in (cache_dir / "samples_meta.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    observed_splits = {entry["family"]: entry["split"] for entry in meta_lines}
    assert observed_splits == expected_splits
    assert set(observed_splits.values()) == {"train", "val", "test"}


def test_local_controller_entrypoints_reserve_dispatch_and_commit_ledgers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget_path = tmp_path / "budget.json"
    gates_path = tmp_path / "gates.json"
    artifacts_dir = tmp_path / "runs"
    BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=200.0)

    seen_timeouts: list[int] = []
    seen_kwargs: list[dict[str, object]] = []

    class FakeModalHandle:
        def __init__(self, responder: Callable[..., dict[str, Any]]) -> None:
            self._responder = responder

        def with_options(self, *, timeout: int) -> "FakeModalHandle":
            seen_timeouts.append(timeout)
            return self

        def remote(self, **kwargs: object) -> dict[str, Any]:
            seen_kwargs.append(kwargs)
            return self._responder(**kwargs)

    gate0_handle = FakeModalHandle(
        lambda **kw: {
            "receipt": {
                "run_id": kw["run_id"],
                "elapsed_seconds": 120.0,
                "gpu_usd": 0.6,
                "cpu_ram_usd": 0.05,
                "incremental_volume_gib": 0.0,
            },
            "parity": {"matched": True, "max_abs_diff": 0.0, "dtype_name": "bfloat16"},
        }
    )
    regen_handle = FakeModalHandle(
        lambda **kw: {
            "receipt": {
                "run_id": kw["run_id"],
                "elapsed_seconds": 300.0,
                "gpu_usd": 1.5,
                "cpu_ram_usd": 0.1,
                "incremental_volume_gib": 0.5,
            },
            "committed_attempts": 5,
            "accepted_turns": 5,
        }
    )
    capture_handle = FakeModalHandle(
        lambda **kw: {
            "receipt": {
                "run_id": kw["run_id"],
                "elapsed_seconds": 400.0,
                "gpu_usd": 2.5,
                "cpu_ram_usd": 0.2,
                "incremental_volume_gib": 10.0,
            },
            "captured_tokens": 100_000,
            "captured_samples": 40,
        }
    )
    monkeypatch.setattr(stage1_mod, "_remote_gate0_parity", gate0_handle)
    monkeypatch.setattr(stage1_mod, "_remote_stage1a_regen", regen_handle)
    monkeypatch.setattr(stage1_mod, "_remote_stage1b_capture", capture_handle)

    run_gate0_parity(
        budget_file=str(budget_path),
        gates_file=str(gates_path),
        artifacts_dir=str(artifacts_dir),
        run_id="gate0_run",
        estimated_usd=10.0,
    )
    assert GateLedger(gates_path).status()["gate_0_stack_parity"] is True
    assert (artifacts_dir / "gate0_run.json").is_file()

    run_stage1a_regen(
        prompts_jsonl_path="prompts.jsonl",
        journal_path="journal.jsonl",
        budget_file=str(budget_path),
        artifacts_dir=str(artifacts_dir),
        run_id="regen_run",
        estimated_usd=20.0,
        max_output_tokens=250_000,
        long_context_quota_pct=15.0,
    )
    assert (artifacts_dir / "regen_run.json").is_file()
    assert seen_kwargs[1]["max_output_tokens"] == 250_000
    assert seen_kwargs[1]["long_context_quota_pct"] == 15.0

    run_stage1b_capture(
        journal_path="journal.jsonl",
        cache_dir="/experiment/tier_a_smoke",
        tier="a",
        smoke=True,
        target_positions=100_000,
        candidate_c=None,
        budget_file=str(budget_path),
        gates_file=str(gates_path),
        artifacts_dir=str(artifacts_dir),
        run_id="smoke_run",
        estimated_usd=25.0,
    )
    assert GateLedger(gates_path).status()["gate_1_100k_smoke"] is True
    assert (artifacts_dir / "smoke_run.json").is_file()
    assert seen_kwargs[2]["target_positions"] == 100_000
    assert len(seen_timeouts) == 3
    assert all(timeout > 0 for timeout in seen_timeouts)

    summary = BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary()
    assert summary.completed_runs == 3
    assert summary.reserved_usd == 0.0
    assert math.isclose(summary.storage_gib, 10.5)


def test_local_entrypoint_annotations_are_modal_cli_primitives() -> None:
    allowed_primitives = (str, int, float, bool, types.NoneType)
    for fn in (run_gate0_parity, run_stage1a_regen, run_stage1b_capture):
        hints = typing.get_type_hints(fn)
        params = inspect.signature(fn).parameters
        for name in params:
            hint = hints[name]
            args = typing.get_args(hint)
            if args:
                assert all(arg in allowed_primitives for arg in args), (fn.__name__, name, hint)
            else:
                assert hint in allowed_primitives, (fn.__name__, name, hint)


def test_async_cache_writer_serializes_consecutive_oversized_samples() -> None:
    max_observed_in_flight = 0
    max_observed_pending = 0
    written_ids: list[str] = []
    lock = threading.Lock()
    active_writes = 0

    class SlowFakeWriter:
        def write_sample(self, **kwargs: object) -> None:
            nonlocal active_writes, max_observed_in_flight, max_observed_pending
            with lock:
                active_writes += 1
                max_observed_in_flight = max(max_observed_in_flight, active_writes)
                max_observed_pending = max(max_observed_pending, len(async_writer._pending))
            time.sleep(0.015)
            with lock:
                written_ids.append(str(kwargs["record_id"]))
                active_writes -= 1

        def close(self) -> None:
            pass

    async_writer = stage1_mod._AsyncCacheWriter(
        SlowFakeWriter(),  # type: ignore[arg-type]
        max_bytes=16,
    )
    for idx in range(4):
        record = TurnAttemptRecord(
            turn_id=f"fam{idx}:t0",
            attempt_index=0,
            prompt_token_ids=(1,),
            completion_token_ids=(2,),
            prompt_len=1,
            completion_len=1,
            finish_reason="stop",
            stop_token_id=154820,
            accounted_output_tokens=1,
        )
        # 32 bytes > max_bytes=16 -> oversized sample
        async_writer.enqueue(record, "train", {"M45": b"x" * 16}, b"y" * 16)
        assert async_writer._in_flight_count <= 1
        assert len(async_writer._pending) <= 1

    async_writer.close()
    assert written_ids == ["fam0:t0", "fam1:t0", "fam2:t0", "fam3:t0"]
    assert max_observed_in_flight == 1
    assert max_observed_pending == 0


def test_stage1_capture_manifest_plan_alignment() -> None:
    plan = build_capture_pool_plan()
    manifest = build_cache_manifest_from_plan(plan, target_revision="46a050be")
    assert manifest.version == 3
    assert manifest.teacher_slot_id == "M45"
    assert len(manifest.slots) == 4 * len(plan.full_stream_decoders) + len(plan.mean_only_decoders)
