"""Experiment-scoped Modal budget ledger, rate tables, and spend-gate tracking."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

DEFAULT_EXPERIMENT_ID = "glm53-layer-stream-exp1"
DEFAULT_BUDGET_CAP_USD = 1000.0
SECONDS_PER_HOUR = 3600.0
CPU_CORE_HOURLY_RATE_USD = 0.04716
RAM_GIB_HOURLY_RATE_USD = 0.007992
VOLUME_V2_MONTHLY_RATE_PER_GIB_USD = 0.09

SPEND_GATES: tuple[str, ...] = (
    "gate_0_stack_parity",
    "gate_1_100k_smoke",
    "gate_2_probe_preflight",
    "gate_3a_single_arm_resume",
    "gate_3b_all_arms_ranked",
    "gate_4a_vllm_rollback",
    "gate_4b_speedup_benchmark",
)


@dataclass(frozen=True)
class StageTopology:
    """Modal compute topology and Volume v2 setting for an experiment stage."""

    stage: str
    gpu_spec: str
    gpu_count: int
    hourly_rate_usd: float
    volume_version: int = 2


MODAL_TOPOLOGIES: dict[str, StageTopology] = {
    "stage_1a": StageTopology(
        stage="stage_1a",
        gpu_spec="4xH200",
        gpu_count=4,
        hourly_rate_usd=18.1584,
        volume_version=2,
    ),
    "stage_1b": StageTopology(
        stage="stage_1b",
        gpu_spec="4xB200",
        gpu_count=4,
        hourly_rate_usd=24.9984,
        volume_version=2,
    ),
    "stage_2": StageTopology(
        stage="stage_2",
        gpu_spec="1xH100",
        gpu_count=1,
        hourly_rate_usd=3.9492,
        volume_version=2,
    ),
    "stage_3": StageTopology(
        stage="stage_3",
        gpu_spec="1xH100",
        gpu_count=1,
        hourly_rate_usd=3.9492,
        volume_version=2,
    ),
    "stage_3_h200": StageTopology(
        stage="stage_3_h200",
        gpu_spec="1xH200",
        gpu_count=1,
        hourly_rate_usd=4.5396,
        volume_version=2,
    ),
    "stage_4": StageTopology(
        stage="stage_4",
        gpu_spec="4xH200",
        gpu_count=4,
        hourly_rate_usd=18.1584,
        volume_version=2,
    ),
}


class BudgetCapExceededError(RuntimeError):
    """Raised when a run or wave reservation would exceed the experiment cap."""


@dataclass(frozen=True)
class BudgetSummary:
    """Snapshot of experiment spend, reservations, cap, and storage footprint."""

    experiment_id: str
    cap_usd: float
    spent_usd: float
    reserved_usd: float
    remaining_usd: float
    storage_gib: float
    estimated_storage_monthly_usd: float
    active_reservations: int
    completed_runs: int

    def to_dict(self) -> dict[str, str | float | int]:
        """Return a JSON-serializable dictionary of the summary fields."""
        return asdict(self)


def _require_finite_positive(value: float, name: str) -> None:
    """Validate that ``value`` is a finite number strictly greater than zero."""
    if not math.isfinite(value) or value <= 0.0:
        message = f"{name} must be a finite positive number; got {value}."
        raise ValueError(message)


def _require_finite_non_negative(value: float, name: str) -> None:
    """Validate that ``value`` is a finite number greater than or equal to zero."""
    if not math.isfinite(value) or value < 0.0:
        message = f"{name} must be a finite non-negative number; got {value}."
        raise ValueError(message)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON to ``path`` via a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _lookup_topology(stage: str) -> StageTopology:
    """Return the Modal topology for ``stage`` or raise ``ValueError``."""
    topology = MODAL_TOPOLOGIES.get(stage)
    if topology is None:
        message = f"Unknown stage {stage!r}; expected one of {sorted(MODAL_TOPOLOGIES)}."
        raise ValueError(message)
    return topology


def _timeout_seconds_for_estimate(stage: str, estimated_usd: float) -> int:
    """Compute a positive container timeout bounded by the reserved GPU budget."""
    _require_finite_positive(estimated_usd, "estimated_usd")
    topology = _lookup_topology(stage)
    timeout_s = int(estimated_usd / topology.hourly_rate_usd * SECONDS_PER_HOUR)
    if timeout_s < 1:
        message = f"Estimated budget ${estimated_usd:.4f} yields <1s timeout for stage {stage!r}."
        raise ValueError(message)
    return timeout_s


def compute_run_cost_usd(
    stage: str,
    elapsed_seconds: float,
    cpu_cores: int = 0,
    ram_gib: float = 0.0,
) -> float:
    """Compute Modal compute cost in USD for a stage run.

    Args:
        stage: Topology key from ``MODAL_TOPOLOGIES``.
        elapsed_seconds: Non-negative container wall-clock duration in seconds.
        cpu_cores: Non-negative CPU core count billed alongside GPUs.
        ram_gib: Non-negative RAM allocation in GiB billed alongside GPUs.

    Raises:
        ValueError: ``stage`` is unknown or any numeric input is negative or non-finite.
    """
    topology = _lookup_topology(stage)
    _require_finite_non_negative(elapsed_seconds, "elapsed_seconds")
    _require_finite_non_negative(cpu_cores, "cpu_cores")
    _require_finite_non_negative(ram_gib, "ram_gib")
    hours = elapsed_seconds / SECONDS_PER_HOUR
    hourly_total = (
        topology.hourly_rate_usd
        + cpu_cores * CPU_CORE_HOURLY_RATE_USD
        + ram_gib * RAM_GIB_HOURLY_RATE_USD
    )
    return hours * hourly_total


def estimate_storage_monthly_usd(volume_gib: float) -> float:
    """Estimate monthly Modal Volume v2 storage cost in USD for ``volume_gib``."""
    _require_finite_non_negative(volume_gib, "volume_gib")
    return volume_gib * VOLUME_V2_MONTHLY_RATE_PER_GIB_USD


class BudgetLedger:
    """Single-writer atomic budget ledger scoped to one experiment ID.

    Tracks reserved and actual Modal spend against a hard cap, rejecting runs
    tagged with any unrelated ``experiment_id``.
    """

    def __init__(
        self,
        ledger_path: Path,
        experiment_id: str = DEFAULT_EXPERIMENT_ID,
        initial_cap_usd: float = DEFAULT_BUDGET_CAP_USD,
    ) -> None:
        """Load an existing ledger or create a new one with ``initial_cap_usd``."""
        self.ledger_path = ledger_path
        self.experiment_id = experiment_id
        if ledger_path.is_file():
            data = json.loads(ledger_path.read_text(encoding="utf-8"))
            stored_experiment = str(data["experiment_id"])
            if stored_experiment != experiment_id:
                message = (
                    f"Refusing to open ledger for unrelated experiment_id {experiment_id!r}; "
                    f"file tracks {stored_experiment!r}."
                )
                raise ValueError(message)
            self._state: dict[str, Any] = data
        else:
            _require_finite_positive(initial_cap_usd, "initial_cap_usd")
            self._state = {
                "experiment_id": experiment_id,
                "cap_usd": float(initial_cap_usd),
                "spent_usd": 0.0,
                "storage_gib": 0.0,
                "reservations": {},
                "completed_runs": [],
                "cap_approvals": [],
            }
            self._save()

    def _save(self) -> None:
        _atomic_write_json(self.ledger_path, self._state)

    def _assert_experiment(self, experiment_id: str) -> None:
        if experiment_id != self.experiment_id:
            message = (
                f"Refusing to record unrelated experiment_id {experiment_id!r}; "
                f"ledger tracks {self.experiment_id!r}."
            )
            raise ValueError(message)

    def _reserved_total(self) -> float:
        reservations: dict[str, dict[str, Any]] = self._state["reservations"]
        return float(sum(float(item["estimated_usd"]) for item in reservations.values()))

    def _completed_run_ids(self) -> set[str]:
        completed: list[dict[str, Any]] = self._state["completed_runs"]
        return {str(item["run_id"]) for item in completed}

    def _assert_run_id_available(self, run_id: str) -> None:
        reservations: dict[str, dict[str, Any]] = self._state["reservations"]
        if run_id in reservations:
            message = f"Run {run_id!r} is already reserved."
            raise ValueError(message)
        if run_id in self._completed_run_ids():
            message = f"Run {run_id!r} has already been completed."
            raise ValueError(message)

    def _assert_within_cap(self, additional_usd: float) -> None:
        cap_usd = float(self._state["cap_usd"])
        spent_usd = float(self._state["spent_usd"])
        storage_usd = estimate_storage_monthly_usd(float(self._state["storage_gib"]))
        reserved_usd = self._reserved_total()
        projected = spent_usd + storage_usd + reserved_usd + additional_usd
        if projected > cap_usd:
            message = (
                f"Reservation of ${additional_usd:.2f} would bring projected spend to "
                f"${projected:.2f} (including ${storage_usd:.2f} monthly storage), "
                f"exceeding cap of ${cap_usd:.2f}."
            )
            raise BudgetCapExceededError(message)

    def reserve_run(
        self,
        run_id: str,
        stage: str,
        estimated_usd: float,
        *,
        experiment_id: str,
    ) -> int:
        """Reserve budget for one run and return its bounded timeout in seconds.

        Args:
            run_id: Unique identifier for the run.
            stage: Stage topology key from ``MODAL_TOPOLOGIES``.
            estimated_usd: Upper-bound USD estimate to reserve.
            experiment_id: Must match the ledger's ``experiment_id``.

        Raises:
            ValueError: Unrelated experiment ID, duplicate run ID, unknown stage,
                or non-positive estimate.
            BudgetCapExceededError: Reservation would exceed the current cap.
        """
        self._assert_experiment(experiment_id)
        timeout_s = _timeout_seconds_for_estimate(stage, estimated_usd)
        self._assert_run_id_available(run_id)
        self._assert_within_cap(estimated_usd)
        reservations: dict[str, dict[str, Any]] = self._state["reservations"]
        reservations[run_id] = {
            "stage": stage,
            "estimated_usd": float(estimated_usd),
            "timeout_seconds": timeout_s,
            "reserved_at": datetime.now(UTC).isoformat(),
        }
        self._save()
        return timeout_s

    def reserve_wave(
        self,
        run_ids: Sequence[str],
        stage: str,
        estimated_usd_per_run: float,
        *,
        experiment_id: str,
    ) -> dict[str, int]:
        """Atomically reserve budget for a parallel wave of runs.

        All runs either reserve together or fail together with zero partial
        reservations written to disk.

        Args:
            run_ids: Non-empty sequence of unique run identifiers.
            stage: Stage topology key from ``MODAL_TOPOLOGIES``.
            estimated_usd_per_run: Upper-bound USD estimate per run.
            experiment_id: Must match the ledger's ``experiment_id``.

        Raises:
            ValueError: Unrelated experiment ID, empty or duplicate run IDs,
                already-reserved run ID, unknown stage, or invalid estimate.
            BudgetCapExceededError: Aggregate wave cost exceeds the current cap.
        """
        self._assert_experiment(experiment_id)
        if not run_ids:
            message = "reserve_wave requires at least one run_id."
            raise ValueError(message)
        if len(set(run_ids)) != len(run_ids):
            message = "reserve_wave received duplicate run_ids."
            raise ValueError(message)
        timeout_s = _timeout_seconds_for_estimate(stage, estimated_usd_per_run)
        for run_id in run_ids:
            self._assert_run_id_available(run_id)
        total_estimated = estimated_usd_per_run * len(run_ids)
        self._assert_within_cap(total_estimated)
        reservations: dict[str, dict[str, Any]] = self._state["reservations"]
        now = datetime.now(UTC).isoformat()
        for run_id in run_ids:
            reservations[run_id] = {
                "stage": stage,
                "estimated_usd": float(estimated_usd_per_run),
                "timeout_seconds": timeout_s,
                "reserved_at": now,
            }
        self._save()
        return dict.fromkeys(run_ids, timeout_s)

    def record_actual(  # noqa: PLR0913 - public ledger contract matches plan spec
        self,
        run_id: str,
        elapsed_seconds: float,
        gpu_usd: float,
        cpu_ram_usd: float,
        storage_gib: float = 0.0,
        *,
        experiment_id: str,
    ) -> None:
        """Release ``run_id``'s reservation and record actual billed costs.

        Args:
            run_id: Reserved run identifier being reconciled.
            elapsed_seconds: Actual container runtime in seconds.
            gpu_usd: Actual GPU spend in USD.
            cpu_ram_usd: Actual CPU and RAM spend in USD.
            storage_gib: Incremental Volume v2 footprint in GiB added by this run.
            experiment_id: Must match the ledger's ``experiment_id``.

        Raises:
            ValueError: Unrelated experiment ID, unreserved or already-recorded
                ``run_id``, or negative/non-finite cost or duration values.
        """
        self._assert_experiment(experiment_id)
        _require_finite_non_negative(elapsed_seconds, "elapsed_seconds")
        _require_finite_non_negative(gpu_usd, "gpu_usd")
        _require_finite_non_negative(cpu_ram_usd, "cpu_ram_usd")
        _require_finite_non_negative(storage_gib, "storage_gib")
        if run_id in self._completed_run_ids():
            message = f"Run {run_id!r} has already been recorded."
            raise ValueError(message)
        reservations: dict[str, dict[str, Any]] = self._state["reservations"]
        if run_id not in reservations:
            message = f"Run {run_id!r} has no active reservation."
            raise ValueError(message)
        reservations.pop(run_id)
        self._state["spent_usd"] = float(self._state["spent_usd"]) + gpu_usd + cpu_ram_usd
        self._state["storage_gib"] = float(self._state["storage_gib"]) + float(storage_gib)
        self._state["completed_runs"].append(
            {
                "run_id": run_id,
                "elapsed_seconds": float(elapsed_seconds),
                "gpu_usd": float(gpu_usd),
                "cpu_ram_usd": float(cpu_ram_usd),
                "storage_gib": float(storage_gib),
                "recorded_at": datetime.now(UTC).isoformat(),
            }
        )
        self._save()

    def approve_cap_increase(self, new_cap_usd: float, *, reason: str) -> None:
        """Raise the experiment budget cap and log the approval reason."""
        _require_finite_positive(new_cap_usd, "new_cap_usd")
        current_cap = float(self._state["cap_usd"])
        if new_cap_usd <= current_cap:
            message = (
                f"new_cap_usd ({new_cap_usd:.2f}) must be greater than "
                f"current cap ({current_cap:.2f})."
            )
            raise ValueError(message)
        if not reason.strip():
            message = "A non-empty approval reason is required to increase the budget cap."
            raise ValueError(message)
        self._state["cap_approvals"].append(
            {
                "previous_cap_usd": current_cap,
                "new_cap_usd": float(new_cap_usd),
                "reason": reason.strip(),
                "approved_at": datetime.now(UTC).isoformat(),
            }
        )
        self._state["cap_usd"] = float(new_cap_usd)
        self._save()

    def summary(self) -> BudgetSummary:
        """Return the current spend, reservation, cap, and storage summary."""
        cap_usd = float(self._state["cap_usd"])
        spent_usd = float(self._state["spent_usd"])
        reserved_usd = self._reserved_total()
        storage_gib = float(self._state["storage_gib"])
        storage_monthly_usd = estimate_storage_monthly_usd(storage_gib)
        return BudgetSummary(
            experiment_id=self.experiment_id,
            cap_usd=cap_usd,
            spent_usd=spent_usd,
            reserved_usd=reserved_usd,
            remaining_usd=cap_usd - spent_usd - storage_monthly_usd - reserved_usd,
            storage_gib=storage_gib,
            estimated_storage_monthly_usd=storage_monthly_usd,
            active_reservations=len(self._state["reservations"]),
            completed_runs=len(self._state["completed_runs"]),
        )


class GateLedger:
    """Atomic JSON ledger enforcing the seven ordered experiment spend gates."""

    def __init__(self, ledger_path: Path) -> None:
        """Load gate states from ``ledger_path`` if present."""
        self.ledger_path = ledger_path
        if ledger_path.is_file():
            self._passed: dict[str, dict[str, str]] = json.loads(
                ledger_path.read_text(encoding="utf-8")
            )["passed"]
        else:
            self._passed = {}

    def _gate_index(self, gate_name: str) -> int:
        if gate_name not in SPEND_GATES:
            message = f"Unknown gate {gate_name!r}; expected one of {SPEND_GATES}."
            raise ValueError(message)
        return SPEND_GATES.index(gate_name)

    def assert_prerequisite_passed(self, gate_name: str) -> None:
        """Verify that every gate preceding ``gate_name`` has passed.

        Raises:
            ValueError: ``gate_name`` is not in ``SPEND_GATES``.
            RuntimeError: An earlier prerequisite gate has not been recorded.
        """
        index = self._gate_index(gate_name)
        for prerequisite in SPEND_GATES[:index]:
            if prerequisite not in self._passed:
                message = (
                    f"Cannot proceed to {gate_name!r}: "
                    f"prerequisite gate {prerequisite!r} has not passed."
                )
                raise RuntimeError(message)

    def record_pass(self, gate_name: str, evidence: str = "") -> None:
        """Record ``gate_name`` as passed after verifying its prerequisites."""
        self.assert_prerequisite_passed(gate_name)
        self._passed[gate_name] = {
            "evidence": evidence,
            "passed_at": datetime.now(UTC).isoformat(),
        }
        _atomic_write_json(self.ledger_path, {"passed": self._passed})

    def status(self) -> dict[str, bool]:
        """Return an ordered mapping of every spend gate to its pass state."""
        return {gate: gate in self._passed for gate in SPEND_GATES}
