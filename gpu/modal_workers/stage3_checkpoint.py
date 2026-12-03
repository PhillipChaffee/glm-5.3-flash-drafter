"""Durable Stage 3 optimizer checkpoints and immutable training endpoints."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from glm_flash_drafter import objectives
from glm_flash_drafter.trainer import (
    RESUME_METADATA_FILENAME,
    ExactResumeMetadata,
    TrainingRunConfig,
    load_and_verify_resume_metadata,
    save_resume_metadata,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

    from glm_flash_drafter.features import FeatureSet

CHECKPOINT_WEIGHTS_FILENAME = "checkpoint.pt"
_FORMAT_VERSION = 1
_ROLLING_FILES = (CHECKPOINT_WEIGHTS_FILENAME, RESUME_METADATA_FILENAME)
_PENDING_SAVE = ".pending-checkpoint"
_SEALED_ENDPOINT = ".sealed-endpoint"


def is_sealed_endpoint(directory: Path) -> bool:
    """Return whether publication of this immutable checkpoint finished."""
    return (directory / _SEALED_ENDPOINT).is_file()


@dataclass
class TrainLoopState:
    """Completed updates, cumulative exposures, and the next supervised draft offset."""

    step: int
    tokens_seen: int
    cursor_idx: int
    block_idx: int = 0
    final_loss: float = 0.0
    block_offset: int = 0

    def remaining_exposures(self, ceiling: int) -> int:
        """Reject a cumulative ceiling behind the last completed or pending exposure."""
        if self.tokens_seen > ceiling:
            message = f"Training ceiling {ceiling} is below {self.tokens_seen} exposures."
            raise ValueError(message)
        return ceiling - self.tokens_seen


def _json_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def training_recipe_sha256(cfg: TrainingRunConfig, *, objective_sha256: str) -> str:
    """Identify the update recipe independently of checkpoint frequency and authorized ceiling."""
    settings = asdict(cfg)
    del settings["total_tokens"], settings["checkpoint_every_steps"]
    return _json_sha256(
        {
            "training": settings,
            "drafter": asdict(cfg.to_drafter_config()),
            "optimizer": "AdamW",
            "objective_sha256": objective_sha256,
            "ce_tv_conf_weights": (
                objectives.CE_WEIGHT,
                objectives.TV_WEIGHT,
                objectives.CONF_WEIGHT,
            ),
            "position_decay": objectives.position_decay_weights(),
        }
    )


def _checkpoint_fields(
    state: TrainLoopState, stream_sha256: str | None, recipe_sha256: str
) -> dict[str, Any]:
    return {
        "format_version": _FORMAT_VERSION,
        "training_stream_sha256": stream_sha256,
        "training_recipe_sha256": recipe_sha256,
        "step": state.step,
        "tokens_seen": state.tokens_seen,
        "sample_index": state.cursor_idx,
        "block_index": state.block_idx,
        "block_offset": state.block_offset,
        "final_loss": state.final_loss,
    }


def rng_state_hash(cpu_state: object, cuda_states: list[Any]) -> str:
    """Hash saved generator bytes in CPU then visible CUDA device order."""
    hashes = [
        hashlib.sha256(cast("Any", s).to(device="cpu").numpy().tobytes()).hexdigest()
        for s in (cpu_state, *cuda_states)
    ]
    return _json_sha256(hashes)


def capture_rng_states(torch_mod: ModuleType) -> tuple[Any, list[Any]]:
    """Capture the default CPU generator and every available CUDA generator."""
    torch = cast("Any", torch_mod)
    return (
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def _checkpoint_digest(fields: Mapping[str, Any], weights_sha256: str) -> str:
    # The plain JSON metadata is also read by older evaluators; keep its schema stable.
    return _json_sha256({**fields, "checkpoint_sha256": weights_sha256})


def _sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _finish_pending_save(directory: Path) -> None:
    # Moving the staged directory commits the whole update. A restart finishes either rename.
    pending = directory / _PENDING_SAVE
    if not pending.is_dir():
        return
    for name in _ROLLING_FILES:
        staged, published = pending / name, directory / name
        if staged.is_file():
            staged.replace(published)
        elif not published.is_file():
            message = f"Found an incomplete pending training checkpoint in {pending}."
            raise ValueError(message)
    _sync_directory(directory)
    pending.rmdir()
    _sync_directory(directory)


def _link_or_copy(source: Path, target: Path) -> None:
    try:
        target.hardlink_to(source)
    except OSError as exc:
        if exc.errno not in {errno.EPERM, errno.ENOTSUP, errno.ENOSYS, errno.EXDEV, errno.EMLINK}:
            raise
        shutil.copyfile(source, target)
        with target.open("rb") as handle:
            os.fsync(handle.fileno())


def _read_checkpoint_payload(
    directory: Path, torch_mod: ModuleType, metadata: ExactResumeMetadata, *, allow_legacy: bool
) -> tuple[dict[str, Any], TrainLoopState]:
    with (directory / CHECKPOINT_WEIGHTS_FILENAME).open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        payload = cast("Any", torch_mod).load(handle, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        message = "Invalid training checkpoint payload."
        raise TypeError(message)
    state = TrainLoopState(
        step=payload["step"],
        tokens_seen=payload["tokens_seen"],
        cursor_idx=payload["sample_index"],
        block_idx=payload["block_index"],
        block_offset=payload.get("block_offset", 0),
        final_loss=payload.get("final_loss", 0.0),
    )
    if metadata.step != state.step or metadata.tokens_seen != state.tokens_seen:
        message = "Training checkpoint counts do not match resume metadata."
        raise ValueError(message)
    if allow_legacy and "format_version" not in payload:
        return payload, state
    if payload.get("format_version") != _FORMAT_VERSION or "block_offset" not in payload:
        message = "Unversioned or unsupported training checkpoint for this objective."
        raise ValueError(message)
    fields = _checkpoint_fields(
        state, payload["training_stream_sha256"], payload["training_recipe_sha256"]
    )
    if metadata.data_cursor_hash != _checkpoint_digest(
        fields, checksum
    ) or metadata.rng_state_hash != rng_state_hash(
        payload["rng_state"], payload["cuda_rng_states"]
    ):
        message = "Training checkpoint weights, RNG or cursor do not match resume metadata."
        raise ValueError(message)
    return payload, state


def evaluation_checkpoint_weights(
    directory: Path,
    torch_mod: ModuleType,
    feature_set: FeatureSet,
    norm: str,
    milestone: int | None,
) -> tuple[Path, ExactResumeMetadata, dict[str, Any]]:
    """Verify a named milestone, or read the legacy evaluation pair when none is requested."""
    if milestone is not None:
        directory = directory / "milestones" / str(milestone)
        if milestone < 1 or not is_sealed_endpoint(directory):
            message = f"Missing or invalid sealed evaluation milestone: {directory}."
            raise ValueError(message)
    metadata = load_and_verify_resume_metadata(directory, feature_set, norm)
    if metadata.arm_name != feature_set.name or (
        milestone is not None and metadata.tokens_seen != milestone
    ):
        message = "Evaluation checkpoint does not match the requested arm and exposure milestone."
        raise ValueError(message)
    payload, _ = _read_checkpoint_payload(
        directory, torch_mod, metadata, allow_legacy=milestone is None
    )
    return directory, metadata, cast("dict[str, Any]", payload["model_state_dict"])


@dataclass(frozen=True)
class TrainingCheckpoint:
    """Bind the model, optimizer, generators and cursor to this training recipe and stream."""

    torch_mod: ModuleType
    drafter: Any
    optimizer: Any
    cfg: TrainingRunConfig
    stream_sha256: str | None
    recipe_sha256: str

    def _metadata(
        self, state: TrainLoopState, fields: Mapping[str, Any], weights_sha256: str, rng_hash: str
    ) -> ExactResumeMetadata:
        return ExactResumeMetadata(
            arm_name=self.cfg.arm_name,
            step=state.step,
            tokens_seen=state.tokens_seen,
            feature_slot_ids=tuple(slot.slot_id for slot in self.cfg.feature_set.slots),
            pre_fc_slot_norm=self.cfg.pre_fc_slot_norm,
            data_cursor_hash=_checkpoint_digest(fields, weights_sha256),
            teacher_norm_frozen=True,
            rng_state_hash=rng_hash,
        )

    def _write_pair(self, directory: Path, state: TrainLoopState) -> ExactResumeMetadata:
        torch = cast("Any", self.torch_mod)
        cpu_rng, cuda_rng = capture_rng_states(self.torch_mod)
        fields = _checkpoint_fields(state, self.stream_sha256, self.recipe_sha256)
        payload = {
            **fields,
            "model_state_dict": self.drafter.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "rng_state": cpu_rng,
            "cuda_rng_states": cuda_rng,
        }
        weights = directory / CHECKPOINT_WEIGHTS_FILENAME
        torch.save(payload, weights)
        with weights.open("rb") as handle:
            os.fsync(handle.fileno())
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        meta = self._metadata(state, fields, checksum, rng_state_hash(cpu_rng, cuda_rng))
        save_resume_metadata(directory, meta)
        return meta

    def save(self, directory: Path, state: TrainLoopState) -> ExactResumeMetadata:
        """Commit a complete, recoverable update to the single-writer rolling checkpoint."""
        if (directory / _SEALED_ENDPOINT).exists():
            message = f"Cannot update an immutable training endpoint in {directory}."
            raise FileExistsError(message)
        directory.mkdir(parents=True, exist_ok=True)
        _finish_pending_save(directory)
        with tempfile.TemporaryDirectory(dir=directory, prefix=".save-") as tmp:
            staged = Path(tmp)
            metadata = self._write_pair(staged, state)
            _sync_directory(staged)
            staged.rename(directory / _PENDING_SAVE)
        _sync_directory(directory)
        _finish_pending_save(directory)
        return metadata

    def _check_resume_contract(self, payload: Mapping[str, Any]) -> None:
        if payload["training_recipe_sha256"] != self.recipe_sha256:
            message = "Training recipe differs from the checkpoint."
            raise ValueError(message)
        if payload["training_stream_sha256"] != self.stream_sha256:
            message = "Training stream differs from the checkpoint."
            raise ValueError(message)

    def _read_pair(
        self, directory: Path, *, expected: ExactResumeMetadata | None = None
    ) -> tuple[TrainLoopState, dict[str, Any]]:
        metadata = load_and_verify_resume_metadata(
            directory, self.cfg.feature_set, self.cfg.pre_fc_slot_norm
        )
        if expected is not None and metadata != expected:
            message = "Training checkpoint differs from the requested immutable endpoint."
            raise ValueError(message)
        if metadata.arm_name != self.cfg.arm_name:
            message = "Training checkpoint arm does not match the training recipe."
            raise ValueError(message)
        payload, state = _read_checkpoint_payload(
            directory, self.torch_mod, metadata, allow_legacy=False
        )
        self._check_resume_contract(payload)
        state.remaining_exposures(self.cfg.total_tokens)
        return state, payload

    def resume(self, directory: Path) -> TrainLoopState:
        """Validate the complete checkpoint before applying model, optimizer or RNG state."""
        _finish_pending_save(directory)
        files = [(directory / name).is_file() for name in _ROLLING_FILES]
        if not any(files) and not (directory / _SEALED_ENDPOINT).exists():
            if (directory / "milestones").exists():
                message = "Missing rolling checkpoint in a run that already published a milestone."
                raise ValueError(message)
            return TrainLoopState(0, 0, 0)
        if not all(files):
            message = f"Found an incomplete training checkpoint in {directory}."
            raise ValueError(message)
        state, payload = self._read_pair(directory)
        torch = cast("Any", self.torch_mod)
        cuda_rng = payload["cuda_rng_states"]
        if len(cuda_rng) != torch.cuda.device_count():
            message = "CUDA generator count differs from the training checkpoint."
            raise ValueError(message)
        self.drafter.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        torch.set_rng_state(payload["rng_state"])
        if cuda_rng:
            torch.cuda.set_rng_state_all(cuda_rng)
        return state

    def resume_endpoint(self, directory: Path) -> TrainLoopState:
        """Load only an immutable milestone at the exact requested exposure count."""
        if not is_sealed_endpoint(directory):
            message = f"Training milestone is not sealed: {directory}."
            raise ValueError(message)
        state = self.resume(directory)
        if state.tokens_seen != self.cfg.total_tokens:
            message = f"Training milestone does not match the requested ceiling: {directory}."
            raise ValueError(message)
        return state

    def snapshot_endpoint(
        self, directory: Path, endpoint_dir: Path, expected: ExactResumeMetadata
    ) -> Path:
        """Publish a verified, complete endpoint without replacing an existing milestone."""
        if expected.tokens_seen != self.cfg.total_tokens:
            message = (
                f"Cannot seal {expected.tokens_seen} exposures at ceiling {self.cfg.total_tokens}."
            )
            raise ValueError(message)
        if endpoint_dir.exists():
            if not is_sealed_endpoint(endpoint_dir):
                message = f"Endpoint destination already exists: {endpoint_dir}."
                raise FileExistsError(message)
            self._read_pair(endpoint_dir, expected=expected)
            return endpoint_dir
        endpoint_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=endpoint_dir.parent, prefix=".endpoint-") as tmp:
            staged = Path(tmp)
            for name in _ROLLING_FILES:
                _link_or_copy(directory / name, staged / name)
            self._read_pair(staged, expected=expected)
            (staged / _SEALED_ENDPOINT).touch(exist_ok=False)
            _sync_directory(staged)
            staged.rename(endpoint_dir)
        _sync_directory(endpoint_dir.parent)
        return endpoint_dir
