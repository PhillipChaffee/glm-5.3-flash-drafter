import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from glm_flash_drafter.budget import (
    DEFAULT_EXPERIMENT_ID,
    BudgetCapExceededError,
    BudgetLedger,
    GateLedger,
)
from glm_flash_drafter.features import build_capture_pool_plan
from gpu.modal_workers.common import (
    EXPERIMENT_VOLUME_NAME,
    GPU_REQUIREMENTS_PATH,
    RunReceipt,
    build_modal_image,
    build_run_receipt,
    execute_budgeted_wave,
    get_experiment_volume,
    get_weights_volume,
)
from gpu.modal_workers.stage1_capture import (
    build_cache_manifest_from_plan,
    run_gate0_parity,
    run_stage1a_regen,
    run_stage1b_capture,
)


def test_execute_budgeted_wave_reserves_atomically_and_commits_receipts(tmp_path: Path) -> None:
    assert EXPERIMENT_VOLUME_NAME == "glm53-layer-stream-exp1-cache"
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


def test_modal_image_and_volume_helpers_use_v2_and_requirements(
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

        def add_local_python_source(self, *modules: str) -> "FakeImage":
            calls["python_sources"] = modules
            return self

    class FakeImageNamespace:
        @staticmethod
        def debian_slim(*, python_version: str) -> FakeImage:
            calls["python_version"] = python_version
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
    assert weights_vol.kwargs == {"create_if_missing": False}
    assert weights_vol.is_read_only is True


def test_stage1_capture_exports_and_manifest_plan_alignment(tmp_path: Path) -> None:
    assert callable(run_gate0_parity)
    assert callable(run_stage1a_regen)
    assert callable(run_stage1b_capture)

    plan = build_capture_pool_plan()
    manifest = build_cache_manifest_from_plan(plan, target_revision="46a050be")
    assert manifest.version == 3
    assert manifest.teacher_slot_id == "M45"
    assert len(manifest.slots) == 4 * len(plan.full_stream_decoders) + len(plan.mean_only_decoders)

    gates = GateLedger(tmp_path / "gates.json")
    assert gates.status()["gate_0_stack_parity"] is False
