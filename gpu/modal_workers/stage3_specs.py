"""Stage 3 feature-set serialization and arm-resolution helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from glm_flash_drafter import features as _features
from glm_flash_drafter.features import CANONICAL_ARMS, FeatureSet, FeatureSlot, StreamMode

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from glm_flash_drafter.drafter import PreFcSlotNorm

_VALID_STREAM_MODES: frozenset[str] = frozenset(
    {"raw_mean", "usage_weighted_mean", "stream_0", "stream_1", "stream_2", "stream_3", "concat4"}
)
_VALID_PRE_FC_NORMS: dict[str, PreFcSlotNorm] = {
    "none": "none",
    "per_slot_rms": "per_slot_rms",
}


def serialize_feature_set(feature_set: FeatureSet) -> list[dict[str, Any]]:
    """Serialize a ``FeatureSet`` into JSON-safe slot dictionaries for remote workers."""
    return [
        {
            "decoder_index": slot.decoder_index,
            "stream_mode": slot.stream_mode,
            "normalization": slot.normalization,
        }
        for slot in feature_set.slots
    ]


def deserialize_feature_set(
    arm_name: str, serialized_slots: Sequence[Mapping[str, Any]]
) -> FeatureSet:
    """Reconstruct a validated ``FeatureSet`` from serialized slot dictionaries."""
    if not serialized_slots:
        message = f"Serialized slots for arm {arm_name!r} must be non-empty."
        raise ValueError(message)
    slots: list[FeatureSlot] = []
    for entry in serialized_slots:
        mode_key = str(entry["stream_mode"])
        if mode_key not in _VALID_STREAM_MODES:
            message = f"Unsupported stream_mode {mode_key!r} for arm {arm_name!r}."
            raise ValueError(message)
        slots.append(
            FeatureSlot(
                int(entry["decoder_index"]),
                cast("StreamMode", mode_key),
                str(entry.get("normalization", "none")),
            )
        )
    return FeatureSet(name=arm_name, slots=tuple(slots))


def load_candidate_c_feature_set(candidate_c_path: Path) -> FeatureSet:
    """Load Candidate C's ``FeatureSet`` locally from a JSON manifest file."""
    raw = json.loads(candidate_c_path.read_text(encoding="utf-8"))
    arm_name = str(raw.get("name", "C")) if isinstance(raw, dict) else "C"
    entries = raw.get("slots") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        message = f"Expected non-empty slot list in {candidate_c_path}."
        raise ValueError(message)
    return deserialize_feature_set(arm_name, entries)


def resolve_stage3_arms(candidate_c_path: Path | None = None) -> tuple[FeatureSet, ...]:
    """Return the deduplicated Stage 3 arm suite including optional Candidate C."""
    arms = list(CANONICAL_ARMS.values())
    if candidate_c_path is not None:
        arms.append(load_candidate_c_feature_set(candidate_c_path))
    return _features.deduplicate_arms(arms)


def resolve_single_arm(arm_name: str, candidate_c: str | None) -> FeatureSet:
    """Resolve a single Stage 3 arm by canonical name or Candidate C manifest path."""
    if arm_name in CANONICAL_ARMS:
        return CANONICAL_ARMS[arm_name]
    if (
        candidate_c is not None
        and (cand := load_candidate_c_feature_set(Path(candidate_c))).name == arm_name
    ):
        return cand
    message = f"Unknown arm {arm_name!r}; expected one of {sorted(CANONICAL_ARMS)} or Candidate C."
    raise ValueError(message)


def parse_pre_fc_norm(value: str) -> PreFcSlotNorm:
    """Validate and return a typed ``PreFcSlotNorm`` option."""
    if value not in _VALID_PRE_FC_NORMS:
        message = f"pre_fc_slot_norm must be one of {sorted(_VALID_PRE_FC_NORMS)}, got {value!r}."
        raise ValueError(message)
    return _VALID_PRE_FC_NORMS[value]
