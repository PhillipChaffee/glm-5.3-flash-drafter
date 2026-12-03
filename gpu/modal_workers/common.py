"""Shared Modal image, Volume v2, and single-writer wave budget orchestration."""

from __future__ import annotations

import importlib
import json
import math
import os
import stat
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from glm_flash_drafter.budget import (
    MODAL_TOPOLOGIES,
    SECONDS_PER_HOUR,
    BudgetCapExceededError,
    BudgetLedger,
    compute_run_cost_usd,
)
from glm_flash_drafter.features import FeatureSet, FeatureSlot, StreamMode

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Sequence

EXPERIMENT_VOLUME_NAME = "glm53-layer-stream-exp1-cache"
WEIGHTS_VOLUME_NAME = "glm-serve-weights"
EXPERIMENT_MOUNT_PATH = "/experiment"
WEIGHTS_MOUNT_PATH = "/weights"
DEFAULT_TARGET_MODEL_PATH = f"{WEIGHTS_MOUNT_PATH}/weights/target"
MODAL_PYTHON_VERSION = "3.12"
GPU_REQUIREMENTS_PATH = Path(__file__).resolve().parents[1] / "requirements-gpu.in"


@dataclass(frozen=True)
class RunReceipt:
    """Actual wall-clock duration, compute spend, and storage delta for one worker run.

    Attributes:
        run_id: Unique run identifier matching the reservation in ``BudgetLedger``.
        elapsed_seconds: Measured container execution duration in seconds.
        gpu_usd: Actual billed GPU spend in USD.
        cpu_ram_usd: Actual billed CPU and RAM spend in USD.
        incremental_volume_gib: Incremental Volume v2 footprint in GiB written by this run.
    """

    run_id: str
    elapsed_seconds: float
    gpu_usd: float
    cpu_ram_usd: float
    incremental_volume_gib: float = 0.0


def build_run_receipt(  # noqa: PLR0913 - mirrors compute_run_cost_usd + storage delta
    stage: str,
    run_id: str,
    elapsed_seconds: float,
    *,
    cpu_cores: int = 0,
    ram_gib: float = 0.0,
    incremental_volume_gib: float = 0.0,
) -> RunReceipt:
    """Compute a ``RunReceipt`` from stage topology rates and measured resource usage.

    Args:
        stage: Stage topology key from ``MODAL_TOPOLOGIES``.
        run_id: Unique identifier for the run.
        elapsed_seconds: Measured container runtime in seconds.
        cpu_cores: Billed CPU core count alongside GPUs.
        ram_gib: Billed RAM allocation in GiB alongside GPUs.
        incremental_volume_gib: Incremental Volume v2 storage written in GiB.

    Returns:
        A ``RunReceipt`` separating GPU spend from CPU/RAM spend.
    """
    gpu_usd = compute_run_cost_usd(stage, elapsed_seconds)
    total_usd = compute_run_cost_usd(
        stage,
        elapsed_seconds,
        cpu_cores=cpu_cores,
        ram_gib=ram_gib,
    )
    return RunReceipt(
        run_id=run_id,
        elapsed_seconds=elapsed_seconds,
        gpu_usd=gpu_usd,
        cpu_ram_usd=max(0.0, total_usd - gpu_usd),
        incremental_volume_gib=incremental_volume_gib,
    )


def modal_gpu_spec(stage: str) -> str:
    """Convert a topology's ``NxGPU`` descriptor into Modal's ``GPU:N`` string.

    Args:
        stage: Stage topology key from ``MODAL_TOPOLOGIES``.

    Returns:
        Modal GPU specification string such as ``"H200:4"`` or ``"H100:1"``.
    """
    topology = MODAL_TOPOLOGIES.get(stage)
    if topology is None:
        message = f"Unknown stage {stage!r}; expected one of {sorted(MODAL_TOPOLOGIES)}."
        raise ValueError(message)
    prefix = f"{topology.gpu_count}x"
    gpu_name = topology.gpu_spec.removeprefix(prefix)
    return f"{gpu_name}:{topology.gpu_count}"


def _import_modal() -> types.ModuleType:
    """Lazily import the Modal SDK so CPU-only test environments need not install it."""
    return importlib.import_module("modal")


MODAL_CUDA_DEVEL_IMAGE = "nvidia/cuda:13.2.0-devel-ubuntu24.04"
MODAL_MAX_TIMEOUT_SECONDS = 86_400
PINNED_TRANSFORMERS_SPEC = (
    "git+https://github.com/huggingface/transformers.git@50e35cc0ca18ec19b80653690de553e6decf74f5"
)


def build_modal_image() -> object:
    """Build the Modal container image from ``gpu/requirements-gpu.in``.

    Uses an NVIDIA CUDA ``devel`` base image so ``nvcc`` is available when
    source-only CUDA extensions such as ``causal-conv1d`` build wheels, then
    overlays the pinned ``transformers`` revision without re-triggering vLLM's
    ``transformers<5.21.0`` cap.

    Returns:
        A configured ``modal.Image`` containing the GPU dependencies and local packages.
    """
    modal = _import_modal()
    return (
        modal.Image.from_registry(
            MODAL_CUDA_DEVEL_IMAGE,
            add_python=MODAL_PYTHON_VERSION,
        )
        .apt_install("git", "build-essential", "ninja-build")
        .pip_install_from_requirements(str(GPU_REQUIREMENTS_PATH))
        .run_commands(
            'CC=gcc CXX=g++ MAX_JOBS=2 TORCH_CUDA_ARCH_LIST="9.0;10.0" '
            "python -m pip install --no-build-isolation causal-conv1d",
            f"python -m pip install --no-deps --force-reinstall {PINNED_TRANSFORMERS_SPEC}",
            "python -m pip install accelerate",
        )
        .run_commands("python -m pip install 'kernels>=0.17.2,<0.18.0'")
        .add_local_python_source("glm_flash_drafter", "gpu")
    )


def get_experiment_volume() -> object:
    """Open the experiment Modal Volume v2 handle, creating it if missing.

    Returns:
        A ``modal.Volume`` handle explicitly pinned to Volume v2.
    """
    modal = _import_modal()
    return modal.Volume.from_name(
        EXPERIMENT_VOLUME_NAME,
        create_if_missing=True,
        version=2,
    )


def get_weights_volume(volume_name: str = WEIGHTS_VOLUME_NAME) -> object:
    """Open the verified 328.37 GB target weights Modal Volume read-only.

    Args:
        volume_name: Name of the pre-populated weights volume on Modal.

    Returns:
        A read-only ``modal.Volume`` handle suitable for worker mounts.
    """
    modal = _import_modal()
    return modal.Volume.from_name(
        volume_name,
        create_if_missing=False,
    ).read_only()


def _existing_run_ids(ledger: BudgetLedger) -> tuple[set[str], set[str]]:
    """Read currently reserved and completed run IDs from ``ledger.ledger_path``."""
    if not ledger.ledger_path.is_file():
        return set(), set()
    state = json.loads(ledger.ledger_path.read_text(encoding="utf-8"))
    reserved = {str(key) for key in state.get("reservations", {})}
    completed = {str(item["run_id"]) for item in state.get("completed_runs", [])}
    return reserved, completed


def _validate_heterogeneous_specs(
    ledger: BudgetLedger,
    stage: str,
    run_specs: Sequence[tuple[str, float]],
) -> None:
    """Pre-validate heterogeneous wave estimates atomically before any reservation write."""
    topology = MODAL_TOPOLOGIES.get(stage)
    if topology is None:
        message = f"Unknown stage {stage!r}; expected one of {sorted(MODAL_TOPOLOGIES)}."
        raise ValueError(message)
    reserved_ids, completed_ids = _existing_run_ids(ledger)
    total_estimated = 0.0
    for run_id, estimated_usd in run_specs:
        if run_id in reserved_ids:
            message = f"Run {run_id!r} is already reserved."
            raise ValueError(message)
        if run_id in completed_ids:
            message = f"Run {run_id!r} has already been completed."
            raise ValueError(message)
        if not math.isfinite(estimated_usd) or estimated_usd <= 0.0:
            message = f"estimated_usd must be a finite positive number; got {estimated_usd}."
            raise ValueError(message)
        if int(estimated_usd / topology.hourly_rate_usd * SECONDS_PER_HOUR) < 1:
            message = (
                f"Estimated budget ${estimated_usd:.4f} yields <1s timeout for stage {stage!r}."
            )
            raise ValueError(message)
        total_estimated += estimated_usd
    remaining = ledger.summary().remaining_usd
    if total_estimated > remaining:
        message = (
            f"Wave reservation of ${total_estimated:.2f} exceeds remaining budget ${remaining:.2f}."
        )
        raise BudgetCapExceededError(message)


def _reserve_wave_specs(
    ledger: BudgetLedger,
    stage: str,
    run_specs: Sequence[tuple[str, float]],
) -> dict[str, int]:
    """Atomically reserve all runs in ``run_specs`` and return per-run timeouts."""
    if not run_specs:
        message = "run_specs must contain at least one (run_id, estimated_usd) entry."
        raise ValueError(message)
    run_ids = [run_id for run_id, _ in run_specs]
    if len(set(run_ids)) != len(run_ids):
        message = "run_specs contains duplicate run_id entries."
        raise ValueError(message)
    estimates = [estimated_usd for _, estimated_usd in run_specs]
    if len(set(estimates)) == 1:
        raw_timeouts = ledger.reserve_wave(
            run_ids,
            stage,
            estimates[0],
            experiment_id=ledger.experiment_id,
        )
        return {
            run_id: min(timeout_s, MODAL_MAX_TIMEOUT_SECONDS)
            for run_id, timeout_s in raw_timeouts.items()
        }
    _validate_heterogeneous_specs(ledger, stage, run_specs)
    return {
        run_id: min(
            ledger.reserve_run(
                run_id,
                stage,
                estimated_usd,
                experiment_id=ledger.experiment_id,
            ),
            MODAL_MAX_TIMEOUT_SECONDS,
        )
        for run_id, estimated_usd in run_specs
    }


def _commit_receipt(ledger: BudgetLedger, expected_run_id: str, receipt: RunReceipt) -> None:
    """Validate receipt identity and commit actuals to ``ledger`` on the local thread."""
    if receipt.run_id != expected_run_id:
        message = f"Receipt run_id mismatch: expected {expected_run_id!r}, got {receipt.run_id!r}."
        raise ValueError(message)
    ledger.record_actual(
        receipt.run_id,
        receipt.elapsed_seconds,
        receipt.gpu_usd,
        receipt.cpu_ram_usd,
        receipt.incremental_volume_gib,
        experiment_id=ledger.experiment_id,
    )


def execute_budgeted_wave(
    ledger: BudgetLedger,
    stage: str,
    run_specs: Sequence[tuple[str, float]],
    dispatch_fn: Callable[[str, int], RunReceipt],
    *,
    max_workers: int | None = None,
) -> list[RunReceipt]:
    """Reserve a wave atomically, dispatch runs, and commit receipts sequentially.

    All ``BudgetLedger`` mutations occur on the calling controller thread so
    ``budget.json`` is never raced across parallel containers. If a run raises,
    completed runs in the same wave still commit their receipts while failed
    runs keep their conservative reservations intact.

    Args:
        ledger: Experiment-scoped single-writer ``BudgetLedger``.
        stage: Stage topology key from ``MODAL_TOPOLOGIES``.
        run_specs: Non-empty sequence of ``(run_id, estimated_usd)`` pairs.
        dispatch_fn: Callable receiving ``(run_id, timeout_seconds)`` and returning
            a ``RunReceipt``.
        max_workers: Optional concurrency limit for dispatching runs in parallel.

    Returns:
        List of committed ``RunReceipt`` objects ordered to match ``run_specs``.
    """
    timeouts = _reserve_wave_specs(ledger, stage, run_specs)
    worker_count = (
        len(run_specs) if max_workers is None else max(1, min(max_workers, len(run_specs)))
    )
    receipts_by_id: dict[str, RunReceipt] = {}
    first_error: BaseException | None = None

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        future_to_run_id: dict[Future[RunReceipt], str] = {
            pool.submit(dispatch_fn, run_id, timeouts[run_id]): run_id for run_id, _ in run_specs
        }
        for future in as_completed(future_to_run_id):
            expected_run_id = future_to_run_id[future]
            try:
                receipt = future.result()
                _commit_receipt(ledger, expected_run_id, receipt)
                receipts_by_id[expected_run_id] = receipt
            except Exception as exc:  # noqa: BLE001 - drain completed receipts before re-raising
                if first_error is None:
                    first_error = exc

    if first_error is not None:
        raise first_error
    return [receipts_by_id[run_id] for run_id, _ in run_specs]


_BF16_ELEMENT_BYTES = 2


def resolve_fast_read_plan(
    cache_dir: Path,
    feature_set: FeatureSet,
) -> tuple[FeatureSet, tuple[bool, ...]]:
    """Replace derived ``raw_mean`` slots with ``concat4`` reads for fast PyTorch reduction."""
    manifest_path = cache_dir / "manifest.json"
    stored_ids: set[str] = set()
    if manifest_path.is_file():
        manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        stored_ids = {
            FeatureSlot(
                decoder_index=int(s["decoder_index"]),
                stream_mode=cast("StreamMode", s["stream_mode"]),
                normalization=str(s.get("normalization", "none")),
            ).slot_id
            for s in manifest_raw.get("slots", [])
        }
    read_slots: list[FeatureSlot] = []
    reduce_flags: list[bool] = []
    for slot in feature_set.slots:
        if slot.stream_mode == "raw_mean" and stored_ids and slot.slot_id not in stored_ids:
            read_slots.append(FeatureSlot(slot.decoder_index, "concat4", slot.normalization))
            reduce_flags.append(True)
        else:
            read_slots.append(slot)
            reduce_flags.append(False)
    return FeatureSet(feature_set.name, tuple(read_slots)), tuple(reduce_flags)


def decode_sample_features(  # noqa: PLR0913, PLR0917 - slot-major bf16 decode & mean reduction
    raw_bytes: bytes,
    seq_len: int,
    read_feature_set: FeatureSet,
    reduce_flags: tuple[bool, ...],
    hidden_size: int,
    torch_mod: object,
) -> object:
    """Decode slot-major bf16 bytes and reduce any flagged ``concat4`` slots to ``raw_mean``."""
    torch = cast("Any", torch_mod)
    if not any(reduce_flags):
        width_units = read_feature_set.total_width_units
        expected_bytes = seq_len * width_units * hidden_size * _BF16_ELEMENT_BYTES
        if len(raw_bytes) != expected_bytes:
            message = f"Expected {expected_bytes} bf16 bytes, got {len(raw_bytes)}."
            raise ValueError(message)
        raw_buf = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint16)
        tensor = raw_buf.view(torch.bfloat16).reshape(width_units, seq_len, hidden_size)
        return cast(
            "object",
            tensor.transpose(0, 1).contiguous().reshape(seq_len, width_units * hidden_size),
        )
    unit_bytes = seq_len * hidden_size * _BF16_ELEMENT_BYTES
    chunks: list[Any] = []
    offset = 0
    for slot, should_reduce in zip(read_feature_set.slots, reduce_flags, strict=True):
        nbytes = slot.width_units * unit_bytes
        slot_bytes = raw_bytes[offset : offset + nbytes]
        offset += nbytes
        raw_buf = torch.frombuffer(bytearray(slot_bytes), dtype=torch.uint16)
        tensor = raw_buf.view(torch.bfloat16).reshape(slot.width_units, seq_len, hidden_size)
        if should_reduce:
            chunks.append(tensor.mean(dim=0))
        else:
            chunks.append(
                tensor.transpose(0, 1).contiguous().reshape(seq_len, slot.width_units * hidden_size)
            )
    if len(chunks) == 1:
        return cast("object", chunks[0])
    return cast("object", torch.cat(chunks, dim=-1))


def directory_size_gib(path: Path) -> float:
    """Count each regular file once, including weights shared with a sealed milestone."""
    total = 0
    linked: set[tuple[int, int]] = set()
    for item in path.rglob("*"):
        entry = item.lstat()
        if not stat.S_ISREG(entry.st_mode):
            continue
        inode = (entry.st_dev, entry.st_ino)
        if entry.st_nlink > 1:
            if inode in linked:
                continue
            linked.add(inode)
        total += entry.st_size
    return total / 1024**3


def commit_volume(volume: object | None) -> None:
    """Commit a Modal Volume handle when present."""
    if callable(commit := getattr(volume, "commit", None)):
        commit()


def invoke_remote(
    remote_handle: object,
    timeout_s: int,
    kwargs: dict[str, Any],
    *,
    gpu_spec: str | None = None,
) -> dict[str, Any]:
    """Call a Modal remote function handle with per-run timeout and optional GPU override."""
    with_options = getattr(remote_handle, "with_options", None)
    if callable(with_options):
        opts: dict[str, Any] = {"timeout": timeout_s}
        if gpu_spec is not None:
            opts["gpu"] = gpu_spec
        return cast("dict[str, Any]", with_options(**opts).remote(**kwargs))
    if callable(remote_handle):
        return cast("dict[str, Any]", remote_handle(**kwargs))
    message = f"Remote handle {remote_handle!r} is neither a Modal Function nor callable."
    raise TypeError(message)


def receipt_from_payload(payload: dict[str, Any]) -> RunReceipt:
    """Extract a validated ``RunReceipt`` from a remote worker JSON payload."""
    r = payload["receipt"]
    return RunReceipt(
        str(r["run_id"]),
        float(r["elapsed_seconds"]),
        float(r["gpu_usd"]),
        float(r["cpu_ram_usd"]),
        float(r.get("incremental_volume_gib", 0.0)),
    )


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write ``payload`` as UTF-8 JSON (rejecting NaN/Infinity)."""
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


__all__ = [
    "DEFAULT_TARGET_MODEL_PATH",
    "EXPERIMENT_MOUNT_PATH",
    "EXPERIMENT_VOLUME_NAME",
    "GPU_REQUIREMENTS_PATH",
    "MODAL_PYTHON_VERSION",
    "WEIGHTS_MOUNT_PATH",
    "WEIGHTS_VOLUME_NAME",
    "RunReceipt",
    "atomic_write_json",
    "build_modal_image",
    "build_run_receipt",
    "commit_volume",
    "decode_sample_features",
    "directory_size_gib",
    "execute_budgeted_wave",
    "get_experiment_volume",
    "get_weights_volume",
    "invoke_remote",
    "modal_gpu_spec",
    "receipt_from_payload",
    "resolve_fast_read_plan",
]
