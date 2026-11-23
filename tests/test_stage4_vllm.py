import inspect
import json
import math
import sys
import types
import typing
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import gpu.modal_workers.stage4_vllm as stage4_mod
from glm_flash_drafter.budget import (
    DEFAULT_EXPERIMENT_ID,
    SPEND_GATES,
    BudgetLedger,
    GateLedger,
)
from glm_flash_drafter.serving_eval import (
    STAGE4_CAPTURE_ATTRIBUTION_STEPS,
    build_gate4a_qualification_matrix,
    build_stage4_benchmark_plan,
)
from gpu.modal_workers.common import modal_gpu_spec
from gpu.modal_workers.stage4_vllm import (
    load_finalist_feature_sets,
    run_gate4a_rollback_qualification,
    run_stage4_speedup_benchmark,
    serialize_feature_set,
)


def _pass_gates_through(gates_path: Path, last_gate: str) -> GateLedger:
    ledger = GateLedger(gates_path)
    idx = SPEND_GATES.index(last_gate)
    for gate in SPEND_GATES[: idx + 1]:
        ledger.record_pass(gate, evidence="test-prereq")
    return ledger


def _write_finalists_file(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_bucket_prompts(prompts_dir: Path, buckets: tuple[str, ...], count: int) -> None:
    prompts_dir.mkdir(parents=True, exist_ok=True)
    for bucket_idx, bucket in enumerate(buckets):
        lines = [
            json.dumps(
                {
                    "prompt_id": f"{bucket}_{idx}",
                    "prompt_token_ids": [10 + bucket_idx, 20 + idx, 30, 40],
                }
            )
            for idx in range(count)
        ]
        (prompts_dir / f"{bucket}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_stage4_local_entrypoint_annotations_are_modal_cli_primitives() -> None:
    allowed_primitives = (str, int, float, bool, types.NoneType)
    for fn in (run_gate4a_rollback_qualification, run_stage4_speedup_benchmark):
        hints = typing.get_type_hints(fn)
        params = inspect.signature(fn).parameters
        for name in params:
            hint = hints[name]
            args = typing.get_args(hint)
            if args:
                assert all(arg in allowed_primitives for arg in args), (fn.__name__, name, hint)
            else:
                assert hint in allowed_primitives, (fn.__name__, name, hint)


def test_load_finalist_feature_sets_and_separate_stream_hook_detection(tmp_path: Path) -> None:
    mean_only_path = _write_finalists_file(
        tmp_path / "mean_only.json",
        {"finalists": ["A", {"name": "G"}]},
    )
    mean_finalists = load_finalist_feature_sets(mean_only_path)
    assert [arm.name for arm in mean_finalists] == ["A", "G"]
    mean_plan = build_stage4_benchmark_plan(mean_finalists)
    assert mean_plan.requires_custom_separate_stream_hook is False

    mixed_path = _write_finalists_file(
        tmp_path / "mixed.json",
        [
            {"arm": "D"},
            {
                "name": "C",
                "slots": [
                    {"decoder_index": 43, "stream_mode": "raw_mean"},
                    {"decoder_index": 29, "stream_mode": "stream_0", "normalization": "rms"},
                ],
            },
        ],
    )
    mixed_finalists = load_finalist_feature_sets(mixed_path)
    assert [arm.name for arm in mixed_finalists] == ["D", "C"]
    mixed_plan = build_stage4_benchmark_plan(mixed_finalists)
    assert mixed_plan.requires_custom_separate_stream_hook is True

    bad_mode_path = _write_finalists_file(
        tmp_path / "bad_mode.json",
        {"finalists": [{"name": "X", "slots": [{"decoder_index": 43, "stream_mode": "invalid"}]}]},
    )
    with pytest.raises(ValueError, match="Unsupported stream_mode"):
        load_finalist_feature_sets(bad_mode_path)

    empty_path = _write_finalists_file(tmp_path / "empty.json", {"finalists": []})
    with pytest.raises(ValueError, match="non-empty finalists"):
        load_finalist_feature_sets(empty_path)

    unknown_path = _write_finalists_file(tmp_path / "unknown.json", {"finalists": ["ZZZ"]})
    with pytest.raises(ValueError, match="Unknown canonical arm"):
        load_finalist_feature_sets(unknown_path)


def test_execute_gate4a_rollback_runs_full_matrix_on_single_4xh200_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine_inits: list[dict[str, Any]] = []
    commits = 0

    class FakeVol:
        def commit(self) -> None:
            nonlocal commits
            commits += 1

    @dataclass
    class FakeCompletion:
        token_ids: list[int]
        finish_reason: str = "stop"
        stop_reason: int | None = None

    class FakeLLM:
        def __init__(self, **kwargs: object) -> None:
            engine_inits.append(dict(kwargs))
            self.spec = kwargs.get("speculative_config")

        def generate(
            self,
            *,
            prompts: list[dict[str, list[int]]],
            sampling_params: dict[str, Any],
        ) -> list[Any]:
            stop_ids = sampling_params.get("stop_token_ids")
            stop_id = stop_ids[0] if stop_ids else None
            tokens = [101, 102, stop_id] if stop_id is not None else [101, 102, 103]
            return [
                types.SimpleNamespace(
                    prompt_token_ids=prompts[0]["prompt_token_ids"],
                    outputs=[FakeCompletion(token_ids=tokens, stop_reason=stop_id)],
                )
            ]

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setattr(stage4_mod, "_EXPERIMENT_VOLUME", FakeVol())

    finalists = [
        serialize_feature_set(arm)
        for arm in load_finalist_feature_sets(
            _write_finalists_file(tmp_path / "test_f4a.json", {"finalists": ["D", "G"]})
        )
    ]
    result = stage4_mod._execute_gate4a_rollback(
        finalists=finalists,
        requires_custom_separate_stream_hook=True,
        run_id="gate4a_unit",
    )

    matrix_len = len(build_gate4a_qualification_matrix())
    assert result["all_passed"] is True
    assert result["cases_per_arm"] == matrix_len
    assert result["total_cases"] == 2 * matrix_len
    assert result["passed_cases"] == 2 * matrix_len
    assert result["failed_cases"] == []
    assert result["receipt"]["run_id"] == "gate4a_unit"
    assert commits == 1
    assert all(cfg["tensor_parallel_size"] == 4 for cfg in engine_inits)
    assert engine_inits[0].get("speculative_config") is None
    assert engine_inits[1]["speculative_config"]["separate_stream_hook"] is True


def test_run_gate4a_rollback_qualification_enforces_prereq_and_commits_ledgers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finalists_path = _write_finalists_file(tmp_path / "top2_finalists.json", {"finalists": ["A"]})
    budget_path = tmp_path / "budget.json"
    gates_path = tmp_path / "gates.json"
    artifacts_dir = tmp_path / "runs"
    BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=200.0)

    # Prerequisite gate_3b_all_arms_ranked not yet passed -> must fail before reserving budget.
    with pytest.raises(RuntimeError, match="gate_4a_vllm_rollback"):
        run_gate4a_rollback_qualification(
            finalists=str(finalists_path),
            budget_file=str(budget_path),
            gates_file=str(gates_path),
            artifacts_dir=str(artifacts_dir),
            run_id="gate4a_blocked",
            estimated_usd=20.0,
        )
    assert (
        BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary().reserved_usd == 0
    )

    _pass_gates_through(gates_path, "gate_3b_all_arms_ranked")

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

    # First verify failure path: commits receipt & writes report, does NOT pass gate.
    failing_handle = FakeModalHandle(
        lambda **kw: {
            "receipt": {
                "run_id": kw["run_id"],
                "elapsed_seconds": 120.0,
                "gpu_usd": 0.6,
                "cpu_ram_usd": 0.05,
                "incremental_volume_gib": 0.0,
            },
            "total_cases": 25,
            "passed_cases": 24,
            "failed_cases": ["A:sweep_a3_mod3_greedy"],
            "all_passed": False,
        }
    )
    monkeypatch.setattr(stage4_mod, "_remote_gate4a_rollback", failing_handle)
    with pytest.raises(RuntimeError, match="Gate 4a rollback qualification failed"):
        run_gate4a_rollback_qualification(
            finalists=str(finalists_path),
            budget_file=str(budget_path),
            gates_file=str(gates_path),
            artifacts_dir=str(artifacts_dir),
            run_id="gate4a_fail",
            estimated_usd=20.0,
        )
    assert GateLedger(gates_path).status()["gate_4a_vllm_rollback"] is False
    assert (artifacts_dir / "gate4a_rollback.json").is_file()

    # Now verify passing path.
    passing_handle = FakeModalHandle(
        lambda **kw: {
            "receipt": {
                "run_id": kw["run_id"],
                "elapsed_seconds": 180.0,
                "gpu_usd": 0.9,
                "cpu_ram_usd": 0.1,
                "incremental_volume_gib": 0.0,
            },
            "total_cases": 25,
            "passed_cases": 25,
            "failed_cases": [],
            "all_passed": True,
        }
    )
    monkeypatch.setattr(stage4_mod, "_remote_gate4a_rollback", passing_handle)
    report = run_gate4a_rollback_qualification(
        finalists=str(finalists_path),
        budget_file=str(budget_path),
        gates_file=str(gates_path),
        artifacts_dir=str(artifacts_dir),
        run_id="gate4a_pass",
        estimated_usd=20.0,
    )
    assert report["all_passed"] is True
    assert report["plan"]["requires_custom_separate_stream_hook"] is False
    assert GateLedger(gates_path).status()["gate_4a_vllm_rollback"] is True
    assert len(seen_timeouts) == 2
    assert all(timeout > 0 for timeout in seen_timeouts)
    assert seen_kwargs[1]["requires_custom_separate_stream_hook"] is False

    summary = BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary()
    assert summary.completed_runs == 2
    assert summary.reserved_usd == 0.0
    assert math.isclose(summary.spent_usd, 1.65)


def test_execute_stage4_speedup_runs_4step_attribution_and_exact_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_dir = tmp_path / "prompts"
    _write_bucket_prompts(prompts_dir, ("code", "chat"), count=2)

    commits = 0
    seen_configs: list[dict[str, Any] | None] = []

    class FakeVol:
        def commit(self) -> None:
            nonlocal commits
            commits += 1

    @dataclass
    class FakeCompletion:
        token_ids: list[int]
        finish_reason: str = "stop"
        stop_reason: int | None = None

    class FakeLLM:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs["tensor_parallel_size"] == 4
            spec = kwargs.get("speculative_config")
            self.spec: dict[str, Any] | None = spec if isinstance(spec, dict) else None
            seen_configs.append(self.spec)

        def generate(
            self,
            *,
            prompts: list[dict[str, list[int]]],
            sampling_params: dict[str, Any],
        ) -> list[Any]:
            is_spec = self.spec is not None and self.spec.get("method") in {
                "dspark",
                "glm5_next_mtp",
            }
            cycles = (
                [
                    {
                        "proposed_draft_tokens": 8,
                        "accepted_draft_tokens": 2,
                        "stopped_on_accepted_token": False,
                    },
                    {
                        "proposed_draft_tokens": 8,
                        "accepted_draft_tokens": 2,
                        "stopped_on_accepted_token": True,
                    },
                ]
                if is_spec
                else []
            )
            return [
                types.SimpleNamespace(
                    prompt_token_ids=prompt["prompt_token_ids"],
                    outputs=[FakeCompletion(token_ids=[1, 2, 3, 4, 5, 6])],
                    spec_decode_cycles=cycles,
                )
                for prompt in prompts
            ]

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setattr(stage4_mod, "_EXPERIMENT_VOLUME", FakeVol())

    finalists_path = _write_finalists_file(tmp_path / "top2.json", {"finalists": ["A", "G"]})
    serialized = [serialize_feature_set(arm) for arm in load_finalist_feature_sets(finalists_path)]

    result = stage4_mod._execute_stage4_speedup(
        finalists=serialized,
        requires_custom_separate_stream_hook=False,
        prompts_dir=str(prompts_dir),
        run_id="stage4_unit",
        interleaved_rounds=2,
        min_prompts_per_bucket=2,
        buckets=["code", "chat"],
        concurrencies=[1, 2],
    )

    assert commits == 1
    assert result["use_forced_acceptance"] is False
    assert tuple(result["capture_attribution"].keys()) == STAGE4_CAPTURE_ATTRIBUTION_STEPS
    assert result["capture_attribution"]["target_only"]["overhead_vs_target_pct"] == 0.0
    # 2 rounds * 4 engines (target_only, native_mtp, A, G) * 2 buckets * 2 concurrencies = 32
    assert len(result["interleaved_rounds"]) == 32
    for arm_name in ("A", "G"):
        acc = result["arms"][arm_name]["acceptance"]
        assert math.isclose(acc["mean_accepted_draft"], 2.0, rel_tol=1e-9)
        assert math.isclose(acc["mean_committed_progress"], 2.5, rel_tol=1e-9)
        assert math.isclose(acc["marginal_survival_by_pos"][1], 1.0, rel_tol=1e-9)
        assert math.isclose(acc["conditional_accept_by_pos"][1], 1.0, rel_tol=1e-9)
        assert math.isclose(acc["marginal_survival_by_pos"][2], 0.0, rel_tol=1e-9)
        assert math.isclose(acc["conditional_accept_by_pos"][2], 0.0, rel_tol=1e-9)


def test_run_stage4_speedup_benchmark_enforces_gate4a_and_writes_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finalists_path = _write_finalists_file(
        tmp_path / "top2_finalists.json",
        {"finalists": ["D", "G"]},
    )
    budget_path = tmp_path / "budget.json"
    gates_path = tmp_path / "gates.json"
    out_path = tmp_path / "stage4_speedup_report.json"
    BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=300.0)

    # Gate 4a not passed -> must fail before budget reservation.
    _pass_gates_through(gates_path, "gate_3b_all_arms_ranked")
    with pytest.raises(RuntimeError, match="gate_4b_speedup_benchmark"):
        run_stage4_speedup_benchmark(
            finalists=str(finalists_path),
            budget_file=str(budget_path),
            gates_file=str(gates_path),
            out=str(out_path),
            run_id="stage4_blocked",
            estimated_usd=80.0,
        )
    assert (
        BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary().reserved_usd == 0
    )

    _pass_gates_through(gates_path, "gate_4a_vllm_rollback")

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
                    "elapsed_seconds": 600.0,
                    "gpu_usd": 3.0,
                    "cpu_ram_usd": 0.2,
                    "incremental_volume_gib": 0.1,
                },
                "use_forced_acceptance": False,
                "capture_attribution": {
                    step: {
                        "generated_tokens": 1000.0,
                        "elapsed_seconds": 10.0,
                        "tokens_per_second": 100.0,
                        "overhead_vs_target_pct": 0.0,
                    }
                    for step in STAGE4_CAPTURE_ATTRIBUTION_STEPS
                },
                "interleaved_rounds": [],
                "arms": {
                    "D": {
                        "tokens_per_second": 210.0,
                        "target_only_tokens_per_second": 100.0,
                        "speedup_vs_target_only": 2.1,
                        "acceptance": {
                            "num_cycles": 10,
                            "mean_accepted_draft": 3.5,
                            "mean_committed_progress": 4.4,
                            "marginal_survival_by_pos": [0.9] * 8,
                            "conditional_accept_by_pos": [0.9] * 8,
                        },
                    },
                    "G": {
                        "tokens_per_second": 190.0,
                        "target_only_tokens_per_second": 100.0,
                        "speedup_vs_target_only": 1.9,
                        "acceptance": {
                            "num_cycles": 10,
                            "mean_accepted_draft": 3.1,
                            "mean_committed_progress": 4.0,
                            "marginal_survival_by_pos": [0.85] * 8,
                            "conditional_accept_by_pos": [0.85] * 8,
                        },
                    },
                },
            }

    monkeypatch.setattr(stage4_mod, "_remote_stage4_speedup", FakeModalHandle())
    report = run_stage4_speedup_benchmark(
        finalists=str(finalists_path),
        budget_file=str(budget_path),
        gates_file=str(gates_path),
        out=str(out_path),
        run_id="stage4_run",
        estimated_usd=80.0,
    )

    assert out_path.is_file()
    persisted = json.loads(out_path.read_text(encoding="utf-8"))
    assert persisted["plan"]["requires_custom_separate_stream_hook"] is True
    assert persisted["plan"]["use_forced_acceptance"] is False
    assert set(persisted["capture_attribution"]) == set(STAGE4_CAPTURE_ATTRIBUTION_STEPS)
    assert math.isclose(report["arms"]["D"]["speedup_vs_target_only"], 2.1)
    assert GateLedger(gates_path).status()["gate_4b_speedup_benchmark"] is True
    assert seen_timeouts == [int(80.0 / 18.1584 * 3600)]
    assert seen_kwargs[0]["requires_custom_separate_stream_hook"] is True
    assert modal_gpu_spec("stage_4") == "H200:4"

    summary = BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary()
    assert summary.completed_runs == 1
    assert summary.reserved_usd == 0.0
    assert math.isclose(summary.spent_usd, 3.2)


@dataclass
class _FakeCompletion:
    token_ids: list[int]
    finish_reason: str = "stop"
    stop_reason: int | None = None


@dataclass
class _FakeEngineState:
    live_engines: int = 0
    max_live_engines: int = 0
    total_shutdowns: int = 0
    prev_engine_ref: weakref.ref[object] | None = None
    spec_configs_seen: list[dict[str, Any] | None] = field(default_factory=list)
    seen_sampling_params: list[dict[str, Any]] = field(default_factory=list)


class _TrackingFakeLLM:
    _state: _FakeEngineState

    def __init__(self, **kwargs: object) -> None:
        state = self._state
        if state.prev_engine_ref is not None:
            assert state.prev_engine_ref() is None, (
                "Previous vllm.LLM instance was still alive when next engine was created."
            )
        state.live_engines += 1
        state.max_live_engines = max(state.max_live_engines, state.live_engines)
        spec = kwargs.get("speculative_config")
        self.spec: dict[str, Any] | None = spec if isinstance(spec, dict) else None
        state.spec_configs_seen.append(self.spec)
        state.prev_engine_ref = weakref.ref(self)

    def generate(
        self,
        *,
        prompts: list[dict[str, list[int]]],
        sampling_params: dict[str, Any],
    ) -> list[Any]:
        self._state.seen_sampling_params.append(sampling_params)
        stop_ids = sampling_params.get("stop_token_ids")
        stop_id = stop_ids[0] if stop_ids else None
        tokens = [101, 102, stop_id] if stop_id is not None else [101, 102, 103]
        is_spec = self.spec is not None and self.spec.get("method") in {
            "dspark",
            "glm5_next_mtp",
        }
        cycles = (
            [
                {
                    "proposed_draft_tokens": 8,
                    "accepted_draft_tokens": 3,
                    "stopped_on_accepted_token": False,
                }
            ]
            if is_spec
            else []
        )
        return [
            types.SimpleNamespace(
                prompt_token_ids=prompt["prompt_token_ids"],
                outputs=[_FakeCompletion(token_ids=tokens, stop_reason=stop_id)],
                spec_decode_cycles=cycles,
            )
            for prompt in prompts
        ]

    def shutdown(self) -> None:
        self._state.live_engines -= 1
        self._state.total_shutdowns += 1


def test_single_live_vllm_engine_concurrency_and_per_arm_separate_stream_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_dir = tmp_path / "prompts"
    _write_bucket_prompts(prompts_dir, ("code",), count=2)
    finalists_path = _write_finalists_file(
        tmp_path / "top2.json",
        {"finalists": ["G", "D"]},
    )
    serialized = [serialize_feature_set(arm) for arm in load_finalist_feature_sets(finalists_path)]

    state = _FakeEngineState()
    llm_cls = type("BoundTrackingFakeLLM", (_TrackingFakeLLM,), {"_state": state})

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = llm_cls  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    gate4a_out = stage4_mod._execute_gate4a_rollback(
        finalists=serialized,
        requires_custom_separate_stream_hook=True,
        run_id="gate4a_concurrency",
    )
    assert gate4a_out["all_passed"] is True
    assert state.max_live_engines == 1
    assert state.live_engines == 0
    assert state.prev_engine_ref is not None
    assert state.prev_engine_ref() is None
    # Gate 4a per-arm hook check: G gets False, D gets True.
    gate4a_specs = [cfg for cfg in state.spec_configs_seen if cfg is not None]
    assert gate4a_specs[0]["model"].endswith("/G")
    assert gate4a_specs[0].get("separate_stream_hook", False) is False
    assert gate4a_specs[1]["model"].endswith("/D")
    assert gate4a_specs[1]["separate_stream_hook"] is True
    # Gate 4a exercises post-rollback continuation (2 * verify_rows) and accepted_draft_tokens.
    spec_params = [p for p in state.seen_sampling_params if "extra_args" in p]
    assert spec_params
    assert all(p["max_tokens"] == 18 for p in spec_params)
    assert {p["extra_args"]["target_accepted_draft_tokens"] for p in spec_params} == set(range(9))

    state.spec_configs_seen.clear()
    stage4_out = stage4_mod._execute_stage4_speedup(
        finalists=serialized,
        requires_custom_separate_stream_hook=True,
        prompts_dir=str(prompts_dir),
        run_id="stage4_concurrency",
        interleaved_rounds=2,
        min_prompts_per_bucket=2,
        buckets=["code"],
        concurrencies=[1],
    )
    assert state.max_live_engines == 1
    assert state.live_engines == 0
    assert state.prev_engine_ref is not None
    assert state.prev_engine_ref() is None
    assert state.total_shutdowns == 3 + 4 + 8  # gate4a(3) + attribution(4) + 2 rounds * 4 engines
    # Even though G was listed first, D is selected for attribution when hook is required.
    assert stage4_out["attributed_arm"] == "D"
    dspark_specs = [
        cfg for cfg in state.spec_configs_seen if cfg is not None and cfg.get("method") == "dspark"
    ]
    g_hooks = {
        cfg.get("separate_stream_hook", False)
        for cfg in dspark_specs
        if cfg["model"].endswith("/G")
    }
    d_hooks = {
        cfg.get("separate_stream_hook", False)
        for cfg in dspark_specs
        if cfg["model"].endswith("/D")
    }
    assert g_hooks == {False}
    assert d_hooks == {True}


def test_gate4a_stochastic_stop_case_allows_independent_sample_trajectories() -> None:
    case = build_gate4a_qualification_matrix()[14]  # stop_154820_slot1 (temperature=1.0)
    assert case.temperature > 0.0
    assert case.stop_token_id is not None

    # Stochastic speculative run may legitimately sample EOS cleanly while target hits max_tokens.
    passed_outcome = stage4_mod._evaluate_rollback_case(
        case,
        target_result=((10, 11, 12), "length", None),
        spec_result=((10, 11, 154827), "stop", 154827),
    )
    assert passed_outcome["passed"] is True
    assert passed_outcome["stop_matched"] is True
    assert passed_outcome["no_trailing_tokens_after_stop"] is True

    # Trailing tokens after the configured stop token must still fail even at temperature > 0.
    trailing_outcome = stage4_mod._evaluate_rollback_case(
        case,
        target_result=((10, 11, 12), "length", None),
        spec_result=((10, case.stop_token_id, 99), "length", None),
    )
    assert trailing_outcome["no_trailing_tokens_after_stop"] is False
    assert trailing_outcome["stop_matched"] is False
    assert trailing_outcome["passed"] is False


def test_gate4a_stop_token_semantics_rejects_trailing_tokens_and_stop_mismatch() -> None:
    cases = build_gate4a_qualification_matrix()
    stop_case = next(c for c in cases if c.stop_token_id is not None)
    assert stop_case.stop_token_id is not None

    # Trailing token emitted after stop_token_id must fail even if stop_token_id is present.
    trailing_outcome = stage4_mod._evaluate_rollback_case(
        stop_case,
        target_result=((10, 11, stop_case.stop_token_id), "stop", stop_case.stop_token_id),
        spec_result=((10, 11, stop_case.stop_token_id, 99), "stop", stop_case.stop_token_id),
    )
    assert trailing_outcome["no_trailing_tokens_after_stop"] is False
    assert trailing_outcome["stop_matched"] is False
    assert trailing_outcome["passed"] is False

    # Stop token mismatch with target must fail.
    mismatch_outcome = stage4_mod._evaluate_rollback_case(
        stop_case,
        target_result=((10, 11, stop_case.stop_token_id), "stop", stop_case.stop_token_id),
        spec_result=((10, 11, stop_case.stop_token_id), "length", None),
    )
    assert mismatch_outcome["stop_matched"] is False
    assert mismatch_outcome["passed"] is False


def test_preflight_validation_persisted_plan_overrides_and_duplicate_finalist_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dup_path = _write_finalists_file(tmp_path / "dup.json", {"finalists": ["A", {"name": "A"}]})
    with pytest.raises(ValueError, match="Duplicate finalist arm name"):
        load_finalist_feature_sets(dup_path)

    with pytest.raises(ValueError, match="finalists must be non-empty"):
        stage4_mod._execute_stage4_speedup(
            finalists=[],
            requires_custom_separate_stream_hook=False,
        )

    valid_finalists = _write_finalists_file(tmp_path / "top2.json", {"finalists": ["A"]})
    serialized = [serialize_feature_set(arm) for arm in load_finalist_feature_sets(valid_finalists)]
    with pytest.raises(ValueError, match="buckets must be non-empty"):
        stage4_mod._execute_stage4_speedup(
            finalists=serialized,
            requires_custom_separate_stream_hook=False,
            buckets=[],
        )

    budget_path = tmp_path / "budget.json"
    gates_path = tmp_path / "gates.json"
    out_path = tmp_path / "stage4_override.json"
    BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=300.0)
    _pass_gates_through(gates_path, "gate_4a_vllm_rollback")

    # Invalid positive integer parameters must fail locally BEFORE budget reservation.
    with pytest.raises(ValueError, match="block_size"):
        run_gate4a_rollback_qualification(
            finalists=str(valid_finalists),
            budget_file=str(budget_path),
            gates_file=str(gates_path),
            block_size=0,
        )
    with pytest.raises(ValueError, match="block_size"):
        run_stage4_speedup_benchmark(
            finalists=str(valid_finalists),
            budget_file=str(budget_path),
            gates_file=str(gates_path),
            out=str(out_path),
            block_size=0,
        )
    with pytest.raises(ValueError, match="max_new_tokens"):
        run_stage4_speedup_benchmark(
            finalists=str(valid_finalists),
            budget_file=str(budget_path),
            gates_file=str(gates_path),
            out=str(out_path),
            max_new_tokens=0,
        )
    with pytest.raises(ValueError, match="interleaved_rounds"):
        run_stage4_speedup_benchmark(
            finalists=str(valid_finalists),
            budget_file=str(budget_path),
            gates_file=str(gates_path),
            out=str(out_path),
            interleaved_rounds=0,
        )
    with pytest.raises(ValueError, match="min_prompts_per_bucket"):
        run_stage4_speedup_benchmark(
            finalists=str(valid_finalists),
            budget_file=str(budget_path),
            gates_file=str(gates_path),
            out=str(out_path),
            min_prompts_per_bucket=-1,
        )
    assert (
        BudgetLedger(budget_path, experiment_id=DEFAULT_EXPERIMENT_ID).summary().reserved_usd == 0
    )

    class StubHandle:
        def with_options(self, *, timeout: int) -> "StubHandle":
            return self

        def remote(self, **kwargs: object) -> dict[str, Any]:
            return {
                "receipt": {
                    "run_id": kwargs["run_id"],
                    "elapsed_seconds": 60.0,
                    "gpu_usd": 0.3,
                    "cpu_ram_usd": 0.05,
                    "incremental_volume_gib": 0.0,
                },
                "capture_attribution": {
                    step: {
                        "generated_tokens": 100.0,
                        "elapsed_seconds": 1.0,
                        "tokens_per_second": 100.0,
                        "overhead_vs_target_pct": 0.0,
                    }
                    for step in STAGE4_CAPTURE_ATTRIBUTION_STEPS
                },
                "interleaved_rounds": [],
                "arms": {},
            }

    monkeypatch.setattr(stage4_mod, "_remote_stage4_speedup", StubHandle())
    run_stage4_speedup_benchmark(
        finalists=str(valid_finalists),
        budget_file=str(budget_path),
        gates_file=str(gates_path),
        out=str(out_path),
        run_id="stage4_override",
        estimated_usd=40.0,
        interleaved_rounds=2,
        min_prompts_per_bucket=10,
    )
    persisted = json.loads(out_path.read_text(encoding="utf-8"))
    assert persisted["plan"]["interleaved_rounds"] == 2
    assert persisted["plan"]["min_prompts_per_bucket"] == 10
