import importlib
import json
import math
import sys
from pathlib import Path

import pytest

from glm_flash_drafter.budget import (
    DEFAULT_BUDGET_CAP_USD,
    DEFAULT_EXPERIMENT_ID,
    MODAL_TOPOLOGIES,
    SPEND_GATES,
    BudgetCapExceededError,
    BudgetLedger,
    GateLedger,
    compute_run_cost_usd,
    estimate_storage_monthly_usd,
)


def test_budget_ledger_stops_at_1000_ignores_other_experiments_and_caps_timeout(
    tmp_path: Path,
) -> None:
    ledger = BudgetLedger(
        tmp_path / "budget.json",
        experiment_id=DEFAULT_EXPERIMENT_ID,
        initial_cap_usd=DEFAULT_BUDGET_CAP_USD,
    )
    with pytest.raises(ValueError, match="unrelated experiment_id"):
        ledger.reserve_run("other_1", "stage_1a", 500.0, experiment_id="other-modal-app")
    assert ledger.summary().spent_usd == 0.0
    timeout_s = ledger.reserve_run("run_1", "stage_1a", 600.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    assert 0 < timeout_s <= int(600.0 / MODAL_TOPOLOGIES["stage_1a"].hourly_rate_usd * 3600)
    ledger.record_actual("run_1", 3600.0, 18.1584, 2.80, 200.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    with pytest.raises(BudgetCapExceededError, match=r"1000\.00"):
        ledger.reserve_run("run_2", "stage_1b", 990.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    ledger.approve_cap_increase(1500.0, reason="User approved continuation")
    assert ledger.reserve_run("run_2", "stage_1b", 990.0, experiment_id=DEFAULT_EXPERIMENT_ID) > 0


def test_reserve_wave_enforces_aggregate_cap_across_parallel_containers(
    tmp_path: Path,
) -> None:
    ledger = BudgetLedger(
        tmp_path / "budget.json",
        experiment_id=DEFAULT_EXPERIMENT_ID,
        initial_cap_usd=100.0,
    )
    with pytest.raises(BudgetCapExceededError, match=r"100\.00"):
        ledger.reserve_wave(
            ["a1", "a2", "a3", "a4"],
            "stage_3",
            30.0,
            experiment_id=DEFAULT_EXPERIMENT_ID,
        )
    assert ledger.summary().reserved_usd == 0.0
    timeouts = ledger.reserve_wave(
        ["a1", "a2", "a3"],
        "stage_3",
        30.0,
        experiment_id=DEFAULT_EXPERIMENT_ID,
    )
    assert set(timeouts) == {"a1", "a2", "a3"}
    assert all(t > 0 for t in timeouts.values())
    assert math.isclose(ledger.summary().reserved_usd, 90.0, rel_tol=1e-9)
    assert len(SPEND_GATES) == 7
    assert all(t.volume_version == 2 for t in MODAL_TOPOLOGIES.values())
    assert 33.60 < estimate_storage_monthly_usd(373.8459) < 33.70
    assert math.isclose(
        compute_run_cost_usd("stage_1a", 3600.0, 16, 256.0),
        18.1584 + 16 * 0.04716 + 256.0 * 0.007992,
        rel_tol=1e-6,
    )
    with pytest.raises(RuntimeError, match="prerequisite gate"):
        GateLedger(tmp_path / "gates.json").assert_prerequisite_passed("gate_1_100k_smoke")


def test_budget_ledger_persistence_and_validation(tmp_path: Path) -> None:
    ledger_path = tmp_path / "nested" / "budget.json"
    ledger = BudgetLedger(ledger_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=250.0)
    ledger.reserve_run("r1", "stage_2", 25.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    ledger.record_actual("r1", 1800.0, 1.9746, 0.50, 100.0, experiment_id=DEFAULT_EXPERIMENT_ID)

    reloaded = BudgetLedger(ledger_path, experiment_id=DEFAULT_EXPERIMENT_ID)
    summary = reloaded.summary()
    assert summary.experiment_id == DEFAULT_EXPERIMENT_ID
    assert math.isclose(summary.cap_usd, 250.0)
    assert math.isclose(summary.spent_usd, 2.4746)
    assert math.isclose(summary.reserved_usd, 0.0)
    assert math.isclose(summary.remaining_usd, 250.0 - 2.4746)
    assert math.isclose(summary.storage_gib, 100.0)
    assert math.isclose(summary.estimated_storage_monthly_usd, 9.0)
    assert summary.active_reservations == 0
    assert summary.completed_runs == 1

    with pytest.raises(ValueError, match="unrelated experiment_id"):
        BudgetLedger(ledger_path, experiment_id="different-exp")


def test_budget_ledger_error_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        BudgetLedger(tmp_path / "bad.json", initial_cap_usd=0.0)

    ledger = BudgetLedger(tmp_path / "budget.json", initial_cap_usd=500.0)
    with pytest.raises(ValueError, match="Unknown stage"):
        ledger.reserve_run("r1", "stage_unknown", 10.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    with pytest.raises(ValueError, match="positive"):
        ledger.reserve_run("r1", "stage_2", 0.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    with pytest.raises(ValueError, match="timeout"):
        ledger.reserve_run("r1", "stage_1b", 0.0001, experiment_id=DEFAULT_EXPERIMENT_ID)

    ledger.reserve_run("dup", "stage_2", 10.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    with pytest.raises(ValueError, match="already reserved"):
        ledger.reserve_run("dup", "stage_2", 10.0, experiment_id=DEFAULT_EXPERIMENT_ID)

    with pytest.raises(ValueError, match="unrelated experiment_id"):
        ledger.reserve_wave(["w1"], "stage_3", 10.0, experiment_id="other")
    with pytest.raises(ValueError, match="at least one run_id"):
        ledger.reserve_wave([], "stage_3", 10.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    with pytest.raises(ValueError, match="duplicate"):
        ledger.reserve_wave(["w1", "w1"], "stage_3", 10.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    with pytest.raises(ValueError, match="already reserved"):
        ledger.reserve_wave(["dup", "w2"], "stage_3", 10.0, experiment_id=DEFAULT_EXPERIMENT_ID)

    with pytest.raises(ValueError, match="unrelated experiment_id"):
        ledger.record_actual("dup", 10.0, 1.0, 0.0, 0.0, experiment_id="other")
    with pytest.raises(ValueError, match="non-negative"):
        ledger.record_actual("dup", -1.0, 1.0, 0.0, 0.0, experiment_id=DEFAULT_EXPERIMENT_ID)

    with pytest.raises(ValueError, match="greater than"):
        ledger.approve_cap_increase(500.0, reason="Not higher")
    with pytest.raises(ValueError, match="reason"):
        ledger.approve_cap_increase(600.0, reason="   ")

    with pytest.raises(ValueError, match="Unknown stage"):
        compute_run_cost_usd("nope", 60.0)
    with pytest.raises(ValueError, match="non-negative"):
        compute_run_cost_usd("stage_2", -1.0)
    with pytest.raises(ValueError, match="non-negative"):
        estimate_storage_monthly_usd(-5.0)


def test_gate_ledger_ordered_progression_and_persistence(tmp_path: Path) -> None:
    gates_path = tmp_path / "gates.json"
    gates = GateLedger(gates_path)
    gates.assert_prerequisite_passed("gate_0_stack_parity")
    gates.record_pass("gate_0_stack_parity", evidence="raw B45 parity ok")
    gates.assert_prerequisite_passed("gate_1_100k_smoke")
    gates.record_pass("gate_1_100k_smoke", evidence="100k smoke ok")

    reloaded = GateLedger(gates_path)
    status = reloaded.status()
    assert status["gate_0_stack_parity"] is True
    assert status["gate_1_100k_smoke"] is True
    assert status["gate_2_probe_preflight"] is False

    with pytest.raises(ValueError, match="Unknown gate"):
        reloaded.assert_prerequisite_passed("gate_99_fake")
    with pytest.raises(RuntimeError, match="prerequisite gate"):
        reloaded.record_pass("gate_3a_single_arm_resume", evidence="skipped gate 2")


def test_cli_budget_status_and_gate_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli_module = importlib.import_module("glm_flash_drafter.__main__")
    cli_main = cli_module.main
    try:
        budget_path = tmp_path / "budget.json"
        ledger = BudgetLedger(budget_path, initial_cap_usd=1000.0)
        ledger.reserve_run("r1", "stage_3_h200", 50.0, experiment_id=DEFAULT_EXPERIMENT_ID)

        assert cli_main(["budget-status", "--budget-file", str(budget_path)]) == 0
        budget_payload = json.loads(capsys.readouterr().out)
        assert budget_payload["experiment_id"] == DEFAULT_EXPERIMENT_ID
        assert math.isclose(budget_payload["reserved_usd"], 50.0)
        assert math.isclose(budget_payload["cap_usd"], 1000.0)

        with pytest.raises(SystemExit, match="Budget ledger not found"):
            cli_main(["budget-status", "--budget-file", str(tmp_path / "missing.json")])

        gates_path = tmp_path / "gates.json"
        gates = GateLedger(gates_path)
        gates.record_pass("gate_0_stack_parity", evidence="verified")
        assert cli_main(["gate-status", "--gates-file", str(gates_path)]) == 0
        gates_payload = json.loads(capsys.readouterr().out)
        assert gates_payload["gates"]["gate_0_stack_parity"] is True
        assert gates_payload["gates"]["gate_1_100k_smoke"] is False
    finally:
        sys.modules.pop("glm_flash_drafter.__main__", None)
