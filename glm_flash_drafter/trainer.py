"""Shared-init matched-control trainer config, valid-count loss, and exact-resume metadata."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from glm_flash_drafter.drafter import GlmDrafterConfig, PreFcSlotNorm

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from glm_flash_drafter.features import FeatureSet, FeatureSlot
    from glm_flash_drafter.objectives import LossSummary

RESUME_METADATA_FILENAME = "resume_metadata.json"

DEFAULT_SEED = 42
DEFAULT_LEARNING_RATE = 3e-4
DEFAULT_BATCH_SIZE = 16
DEFAULT_GRAD_ACCUM_STEPS = 1
DEFAULT_TOTAL_TOKENS = 1_000_000
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_WARMUP_RATIO = 0.05
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_CHECKPOINT_EVERY_STEPS = 500

_SEED_MASK_63BIT = (1 << 63) - 1
_VALID_PRE_FC_SLOT_NORMS: dict[str, PreFcSlotNorm] = {
    "none": "none",
    "per_slot_rms": "per_slot_rms",
}
_RESUME_METADATA_KEYS = frozenset(
    {
        "arm_name",
        "step",
        "tokens_seen",
        "feature_slot_ids",
        "pre_fc_slot_norm",
        "data_cursor_hash",
        "teacher_norm_frozen",
        "rng_state_hash",
    }
)


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        message = f"{name} must be a non-empty string."
        raise ValueError(message)
    return value


def _require_int(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        bound = "positive" if minimum == 1 else f">= {minimum}"
        message = f"{name} must be a {bound} integer, got {value!r}."
        raise ValueError(message)
    return value


def _require_finite_float(
    value: float,
    name: str,
    *,
    strictly_positive: bool = False,
    upper_exclusive: float | None = None,
) -> None:
    if isinstance(value, bool) or not math.isfinite(value):
        message = f"{name} must be a finite float, got {value!r}."
        raise ValueError(message)
    if strictly_positive and value <= 0.0:
        message = f"{name} must be positive, got {value}."
        raise ValueError(message)
    if not strictly_positive and value < 0.0:
        message = f"{name} must be non-negative, got {value}."
        raise ValueError(message)
    if upper_exclusive is not None and value >= upper_exclusive:
        message = f"{name} must be < {upper_exclusive}, got {value}."
        raise ValueError(message)


def _parse_pre_fc_slot_norm(value: object) -> PreFcSlotNorm:
    if isinstance(value, str) and value in _VALID_PRE_FC_SLOT_NORMS:
        return _VALID_PRE_FC_SLOT_NORMS[value]
    valid = sorted(_VALID_PRE_FC_SLOT_NORMS)
    message = f"pre_fc_slot_norm must be one of {valid}, got {value!r}."
    raise ValueError(message)


@dataclass(frozen=True)
class TrainingRunConfig:
    """Matched-control training hyperparameters for a single drafter arm.

    Attributes:
        arm_name: Logical experiment arm identifier (for example, ``"G"`` or ``"H"``).
        feature_set: Ordered context-feature slots projected into the drafter.
        seed: Base random seed shared across matched arms.
        learning_rate: Peak optimizer learning rate.
        batch_size: Per-step microbatch size.
        grad_accum_steps: Number of microbatches accumulated per optimizer step.
        total_tokens: Target training token budget.
        pre_fc_slot_norm: Optional per-slot RMSNorm applied before context projection.
        weight_decay: AdamW weight decay coefficient.
        warmup_ratio: Fraction of training steps used for linear learning-rate warmup.
        max_grad_norm: Global gradient-norm clipping threshold.
        checkpoint_every_steps: Optimizer-step interval between exact-resume checkpoints.
    """

    arm_name: str
    feature_set: FeatureSet
    seed: int = DEFAULT_SEED
    learning_rate: float = DEFAULT_LEARNING_RATE
    batch_size: int = DEFAULT_BATCH_SIZE
    grad_accum_steps: int = DEFAULT_GRAD_ACCUM_STEPS
    total_tokens: int = DEFAULT_TOTAL_TOKENS
    pre_fc_slot_norm: PreFcSlotNorm = "none"
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    warmup_ratio: float = DEFAULT_WARMUP_RATIO
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM
    checkpoint_every_steps: int = DEFAULT_CHECKPOINT_EVERY_STEPS

    def __post_init__(self) -> None:
        """Validate matched-control hyperparameters and slot normalization mode."""
        _require_non_empty_str(self.arm_name, "arm_name")
        _require_int(self.seed, "seed", minimum=0)
        _require_finite_float(self.learning_rate, "learning_rate", strictly_positive=True)
        _require_int(self.batch_size, "batch_size", minimum=1)
        _require_int(self.grad_accum_steps, "grad_accum_steps", minimum=1)
        _require_int(self.total_tokens, "total_tokens", minimum=1)
        _parse_pre_fc_slot_norm(self.pre_fc_slot_norm)
        _require_finite_float(self.weight_decay, "weight_decay")
        _require_finite_float(self.warmup_ratio, "warmup_ratio", upper_exclusive=1.0)
        _require_finite_float(self.max_grad_norm, "max_grad_norm", strictly_positive=True)
        _require_int(self.checkpoint_every_steps, "checkpoint_every_steps", minimum=1)

    def to_drafter_config(self) -> GlmDrafterConfig:
        """Build the matching ``GlmDrafterConfig`` for this training run."""
        return GlmDrafterConfig(
            feature_set=self.feature_set,
            pre_fc_slot_norm=self.pre_fc_slot_norm,
        )


@dataclass(frozen=True)
class ExactResumeMetadata:
    """Exact-resume provenance metadata persisted alongside a training checkpoint.

    Refuses any state where ``teacher_norm_frozen`` is not ``True`` so a resumed run
    can never silently drift the frozen target teacher normalization.

    Attributes:
        arm_name: Logical experiment arm identifier.
        step: Completed optimizer step count.
        tokens_seen: Cumulative supervised tokens processed through ``step``.
        feature_slot_ids: Ordered canonical slot identifiers active in the checkpoint.
        pre_fc_slot_norm: Pre-``fc`` slot normalization mode active in the checkpoint.
        data_cursor_hash: Deterministic digest of the dataloader stream cursor.
        teacher_norm_frozen: Confirmation that target ``teacher_norm`` remained frozen.
        rng_state_hash: Deterministic digest of the saved RNG state.
    """

    arm_name: str
    step: int
    tokens_seen: int
    feature_slot_ids: tuple[str, ...]
    pre_fc_slot_norm: PreFcSlotNorm
    data_cursor_hash: str
    teacher_norm_frozen: bool
    rng_state_hash: str

    def __post_init__(self) -> None:
        """Validate all exact-resume invariants, including frozen ``teacher_norm``."""
        _require_non_empty_str(self.arm_name, "arm_name")
        _require_int(self.step, "step", minimum=0)
        _require_int(self.tokens_seen, "tokens_seen", minimum=0)
        if not self.feature_slot_ids or any(
            not isinstance(slot_id, str) or not slot_id.strip() for slot_id in self.feature_slot_ids
        ):
            message = "feature_slot_ids must be a non-empty tuple of non-empty strings."
            raise ValueError(message)
        _parse_pre_fc_slot_norm(self.pre_fc_slot_norm)
        _require_non_empty_str(self.data_cursor_hash, "data_cursor_hash")
        if self.teacher_norm_frozen is not True:
            message = "teacher_norm must remain frozen (teacher_norm_frozen=True)."
            raise ValueError(message)
        _require_non_empty_str(self.rng_state_hash, "rng_state_hash")


def derive_feature_block_seed(slot: FeatureSlot, base_seed: int = DEFAULT_SEED) -> int:
    """Derive a deterministic 63-bit initialization seed for one ``fc`` feature slot block.

    Keyed by ``(base_seed, slot.slot_id, slot.normalization)`` via SHA-256 so identical
    feature slots across different arms receive the exact same ``fc`` block initialization.
    The usage-weighted treatment inherits the corresponding raw mean's seed, not its identity.

    Args:
        slot: Context-feature slot whose ``fc`` input block is being initialized.
        base_seed: Non-negative experiment base seed shared across matched arms.

    Returns:
        Deterministic non-negative 63-bit integer seed.
    """
    _require_int(base_seed, "base_seed", minimum=0)
    seed_slot_id = (
        f"M{slot.boundary_index}" if slot.stream_mode == "usage_weighted_mean" else slot.slot_id
    )
    key_bytes = json.dumps(
        [base_seed, seed_slot_id, slot.normalization],
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(key_bytes).digest()
    return int.from_bytes(digest[:8], byteorder="big") & _SEED_MASK_63BIT


def assert_matched_shared_init(
    trunk_hashes_a: Mapping[str, str],
    trunk_hashes_b: Mapping[str, str],
    fc_block_hashes_a: Mapping[str, str],
    fc_block_hashes_b: Mapping[str, str],
) -> None:
    """Verify two arms share identical trunk weights and overlapping ``fc`` block weights.

    Args:
        trunk_hashes_a: Parameter digest map for the shared trunk of arm A.
        trunk_hashes_b: Parameter digest map for the shared trunk of arm B.
        fc_block_hashes_a: Per-slot ``fc`` block digest map for arm A.
        fc_block_hashes_b: Per-slot ``fc`` block digest map for arm B.

    Raises:
        ValueError: If trunk key sets or hashes differ, or if any slot present in both
            ``fc`` block maps has a different digest.
    """
    keys_a = set(trunk_hashes_a.keys())
    keys_b = set(trunk_hashes_b.keys())
    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)
        only_b = sorted(keys_b - keys_a)
        message = f"shared trunk hash mismatch: key sets differ (only_a={only_a}, only_b={only_b})."
        raise ValueError(message)

    for key in sorted(keys_a):
        if trunk_hashes_a[key] != trunk_hashes_b[key]:
            message = (
                f"shared trunk hash mismatch for {key!r}: "
                f"{trunk_hashes_a[key]!r} != {trunk_hashes_b[key]!r}."
            )
            raise ValueError(message)

    for slot_id in sorted(set(fc_block_hashes_a.keys()) & set(fc_block_hashes_b.keys())):
        if fc_block_hashes_a[slot_id] != fc_block_hashes_b[slot_id]:
            message = (
                f"shared fc block hash mismatch for slot {slot_id!r}: "
                f"{fc_block_hashes_a[slot_id]!r} != {fc_block_hashes_b[slot_id]!r}."
            )
            raise ValueError(message)


def accumulate_valid_count_loss(
    microbatch_sums_and_counts: Sequence[tuple[float, int]],
) -> float:
    """Compute exact valid-count-weighted loss across gradient-accumulation microbatches.

    Computes ``sum(loss_sum) / sum(valid_count)`` rather than a mean of microbatch means,
    preventing variable-length or partially masked microbatches from biasing gradients.

    Args:
        microbatch_sums_and_counts: Non-empty sequence of ``(loss_sum, valid_count)`` pairs.

    Returns:
        Exact valid-token mean loss across all microbatches.
    """
    if not microbatch_sums_and_counts:
        message = "microbatch_sums_and_counts must be non-empty."
        raise ValueError(message)

    total_loss_sum = 0.0
    total_valid_count = 0
    for loss_sum, valid_count in microbatch_sums_and_counts:
        if isinstance(loss_sum, bool) or not math.isfinite(loss_sum):
            message = f"microbatch loss_sum must be finite, got {loss_sum!r}."
            raise ValueError(message)
        _require_int(valid_count, "valid_count", minimum=0)
        if valid_count == 0 and loss_sum != 0.0:
            message = f"microbatch with zero valid_count must have zero loss_sum, got {loss_sum}."
            raise ValueError(message)
        total_loss_sum += loss_sum
        total_valid_count += valid_count

    if total_valid_count <= 0:
        message = "Total valid_count across microbatches must be positive."
        raise ValueError(message)

    return total_loss_sum / total_valid_count


def accumulate_loss_summaries(summaries: Sequence[LossSummary]) -> float:
    """Accumulate ``LossSummary`` microbatches by exact valid-position weighting."""
    pairs = [
        (summary.total_loss * summary.valid_count, summary.valid_count) for summary in summaries
    ]
    return accumulate_valid_count_loss(pairs)


def save_resume_metadata(checkpoint_dir: Path, metadata: ExactResumeMetadata) -> Path:
    """Atomically write exact-resume metadata JSON inside ``checkpoint_dir``.

    Args:
        checkpoint_dir: Target checkpoint directory (created if missing).
        metadata: Validated exact-resume metadata record.

    Returns:
        Path to the persisted ``resume_metadata.json`` file.
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target_path = checkpoint_dir / RESUME_METADATA_FILENAME
    payload = {
        "arm_name": metadata.arm_name,
        "step": metadata.step,
        "tokens_seen": metadata.tokens_seen,
        "feature_slot_ids": list(metadata.feature_slot_ids),
        "pre_fc_slot_norm": metadata.pre_fc_slot_norm,
        "data_cursor_hash": metadata.data_cursor_hash,
        "teacher_norm_frozen": metadata.teacher_norm_frozen,
        "rng_state_hash": metadata.rng_state_hash,
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=checkpoint_dir,
            prefix=".resume_metadata.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(target_path)
    except BaseException:  # pragma: no cover
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
        raise
    return target_path


def _parse_resume_metadata_payload(raw: object) -> ExactResumeMetadata:
    if not isinstance(raw, dict):
        message = "Resume metadata must be a JSON object."
        raise TypeError(message)

    keys = frozenset(raw.keys())
    missing = sorted(_RESUME_METADATA_KEYS - keys)
    if missing:
        message = f"Resume metadata is missing required key(s): {missing}."
        raise ValueError(message)
    unexpected = sorted(keys - _RESUME_METADATA_KEYS)
    if unexpected:
        message = f"Resume metadata contains unexpected key(s): {unexpected}."
        raise ValueError(message)

    raw_slots = raw["feature_slot_ids"]
    if not isinstance(raw_slots, list) or not all(isinstance(item, str) for item in raw_slots):
        message = "feature_slot_ids must be a JSON list of strings."
        raise ValueError(message)

    raw_frozen = raw["teacher_norm_frozen"]
    if not isinstance(raw_frozen, bool):
        message = f"teacher_norm_frozen must be a boolean, got {type(raw_frozen).__name__}."
        raise TypeError(message)
    if not raw_frozen:
        message = "Refusing resume: teacher_norm must remain frozen (teacher_norm_frozen=True)."
        raise ValueError(message)

    return ExactResumeMetadata(
        arm_name=_require_non_empty_str(raw["arm_name"], "arm_name"),
        step=_require_int(raw["step"], "step", minimum=0),
        tokens_seen=_require_int(raw["tokens_seen"], "tokens_seen", minimum=0),
        feature_slot_ids=tuple(raw_slots),
        pre_fc_slot_norm=_parse_pre_fc_slot_norm(raw["pre_fc_slot_norm"]),
        data_cursor_hash=_require_non_empty_str(raw["data_cursor_hash"], "data_cursor_hash"),
        teacher_norm_frozen=raw_frozen,
        rng_state_hash=_require_non_empty_str(raw["rng_state_hash"], "rng_state_hash"),
    )


def load_and_verify_resume_metadata(
    checkpoint_dir: Path,
    expected_feature_set: FeatureSet,
    expected_pre_fc_slot_norm: str,
) -> ExactResumeMetadata:
    """Load exact-resume metadata and verify slot, normalization, and frozen-teacher invariants.

    Args:
        checkpoint_dir: Checkpoint directory containing ``resume_metadata.json``.
        expected_feature_set: Active feature set that the resumed run expects.
        expected_pre_fc_slot_norm: Active pre-``fc`` slot normalization mode.

    Returns:
        Validated ``ExactResumeMetadata`` matching the expected run configuration.

    Raises:
        FileNotFoundError: If ``resume_metadata.json`` does not exist.
        ValueError: If the JSON schema is invalid, ``teacher_norm_frozen`` is not ``True``,
            the feature slots differ, or ``pre_fc_slot_norm`` differs.
    """
    expected_norm = _parse_pre_fc_slot_norm(expected_pre_fc_slot_norm)
    target_path = checkpoint_dir / RESUME_METADATA_FILENAME
    raw = json.loads(target_path.read_text(encoding="utf-8"))
    metadata = _parse_resume_metadata_payload(raw)

    expected_slot_ids = tuple(slot.slot_id for slot in expected_feature_set.slots)
    if metadata.feature_slot_ids != expected_slot_ids:
        message = (
            f"feature slots mismatch: checkpoint has {metadata.feature_slot_ids}, "
            f"expected {expected_slot_ids}."
        )
        raise ValueError(message)

    if metadata.pre_fc_slot_norm != expected_norm:
        message = (
            f"pre_fc_slot_norm mismatch: checkpoint has {metadata.pre_fc_slot_norm!r}, "
            f"expected {expected_norm!r}."
        )
        raise ValueError(message)

    return metadata


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CHECKPOINT_EVERY_STEPS",
    "DEFAULT_GRAD_ACCUM_STEPS",
    "DEFAULT_LEARNING_RATE",
    "DEFAULT_MAX_GRAD_NORM",
    "DEFAULT_SEED",
    "DEFAULT_TOTAL_TOKENS",
    "DEFAULT_WARMUP_RATIO",
    "DEFAULT_WEIGHT_DECAY",
    "RESUME_METADATA_FILENAME",
    "ExactResumeMetadata",
    "TrainingRunConfig",
    "accumulate_loss_summaries",
    "accumulate_valid_count_loss",
    "assert_matched_shared_init",
    "derive_feature_block_seed",
    "load_and_verify_resume_metadata",
    "save_resume_metadata",
]
