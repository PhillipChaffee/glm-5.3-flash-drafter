"""Canonical GLM-5.3-Flash feature manifests, 8-arm registry, and capture pool plan."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

NUM_DECODER_LAYERS = 45
HIDDEN_SIZE = 4096
VOCAB_SIZE = 154_880
HC_MULT = 4

DSA_DECODER_INDICES: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43)
DENSE_FFN_DECODER_INDICES: tuple[int, ...] = (0, 1, 2)

type StreamMode = Literal[
    "raw_mean", "usage_weighted_mean", "stream_0", "stream_1", "stream_2", "stream_3", "concat4"
]

_FULL_STREAM_DECODERS: tuple[int, ...] = (2, 3, 8, 17, 26, 29, 31, 35, 41, 42, 43, 44)
_MEAN_ONLY_DECODERS: tuple[int, ...] = (19, 27, 39)


def _validate_decoder_index(decoder_index: int, label: str = "decoder_index") -> None:
    if not 0 <= decoder_index < NUM_DECODER_LAYERS:
        message = f"{label} must be in [0, {NUM_DECODER_LAYERS - 1}], got {decoder_index}."
        raise ValueError(message)


@dataclass(frozen=True)
class FeatureSlot:
    """One ordered context-feature slot drawn from a target decoder boundary.

    Attributes:
        decoder_index: Zero-indexed target decoder producing the output hidden state.
        stream_mode: Reduction or slice applied to the 4-stream output hidden state.
        normalization: Preprocessing identifier applied before drafter projection.
    """

    decoder_index: int
    stream_mode: StreamMode
    normalization: str = "none"

    def __post_init__(self) -> None:
        """Validate decoder bounds and normalization tag."""
        _validate_decoder_index(self.decoder_index)
        if not self.normalization:
            message = "normalization must be a non-empty string."
            raise ValueError(message)

    @property
    def boundary_index(self) -> int:
        """Return the 1-indexed boundary number after this decoder."""
        return self.decoder_index + 1

    @property
    def width_units(self) -> int:
        """Return how many hidden-size vectors this slot contributes."""
        return HC_MULT if self.stream_mode == "concat4" else 1

    @property
    def slot_id(self) -> str:
        """Return the canonical slot identifier using CONTEXT.md boundary notation."""
        if self.stream_mode == "raw_mean":
            return f"M{self.boundary_index}"
        if self.stream_mode == "usage_weighted_mean":
            return f"B{self.boundary_index}.usage_weighted_mean"
        if self.stream_mode == "concat4":
            return f"B{self.boundary_index}.concat4"
        stream_index = self.stream_mode.removeprefix("stream_")
        return f"B{self.boundary_index}.S{stream_index}"


@dataclass(frozen=True)
class FeatureSet:
    """An ordered selection of context features supplied to a drafter arm.

    Attributes:
        name: Logical arm identifier.
        slots: Ordered feature slots concatenated into the drafter input projection.
    """

    name: str
    slots: tuple[FeatureSlot, ...]

    def __post_init__(self) -> None:
        """Validate that the arm name and slot sequence are non-empty."""
        if not self.name:
            message = "FeatureSet name must be non-empty."
            raise ValueError(message)
        if not self.slots:
            message = "FeatureSet slots must be non-empty."
            raise ValueError(message)

    @property
    def total_width_units(self) -> int:
        """Return the total number of hidden-size vectors across all slots."""
        return sum(slot.width_units for slot in self.slots)

    @property
    def projected_input_dim(self) -> int:
        """Return the concatenated feature dimension entering the drafter input projection."""
        return self.total_width_units * HIDDEN_SIZE

    @property
    def decoder_indices(self) -> tuple[int, ...]:
        """Return unique zero-indexed decoder indices in first-seen slot order."""
        return tuple(dict.fromkeys(slot.decoder_index for slot in self.slots))


@dataclass(frozen=True)
class CapturePoolPlan:
    """Target boundaries recorded in the capture pool for each token.

    Attributes:
        full_stream_decoders: Decoders stored with all four mHC streams (`B_k`).
        mean_only_decoders: Decoders stored only as their unweighted stream mean (`M_k`).
        teacher_decoder: Final decoder whose raw stream mean supplies the teacher state.
    """

    full_stream_decoders: tuple[int, ...]
    mean_only_decoders: tuple[int, ...]
    teacher_decoder: int = NUM_DECODER_LAYERS - 1

    def __post_init__(self) -> None:
        """Validate decoder ranges and ensure full-stream and mean-only sets are disjoint."""
        for index in (*self.full_stream_decoders, *self.mean_only_decoders):
            _validate_decoder_index(index, label="decoder index")
        _validate_decoder_index(self.teacher_decoder, label="teacher_decoder")
        overlap = set(self.full_stream_decoders).intersection(self.mean_only_decoders)
        if overlap:
            message = f"Capture pool decoders must not overlap: {sorted(overlap)}."
            raise ValueError(message)

    @property
    def total_vectors_per_token(self) -> int:
        """Return the number of hidden-size vectors stored per token including teacher M45."""
        return HC_MULT * len(self.full_stream_decoders) + len(self.mean_only_decoders) + 1


def _raw_mean_arm(name: str, decoder_indices: Sequence[int]) -> FeatureSet:
    return FeatureSet(
        name=name,
        slots=tuple(FeatureSlot(index, "raw_mean") for index in decoder_indices),
    )


CANONICAL_ARMS: Mapping[str, FeatureSet] = MappingProxyType(
    {
        "H": _raw_mean_arm("H", (19, 27, 31, 35, 39, 43)),
        "A": _raw_mean_arm("A", (42, 43, 44)),
        "B": _raw_mean_arm("B", (8, 17, 26, 35, 44)),
        "D": FeatureSet(
            name="D",
            slots=(
                FeatureSlot(44, "stream_0"),
                FeatureSlot(44, "stream_1"),
                FeatureSlot(44, "stream_2"),
                FeatureSlot(44, "stream_3"),
                FeatureSlot(29, "stream_0"),
            ),
        ),
        "E": _raw_mean_arm("E", (2, 41, 42, 43)),
        "F": _raw_mean_arm("F", (2, 3, 41, 42, 43)),
        "G": _raw_mean_arm("G", (41, 42, 43)),
    }
)


def build_capture_pool_plan(*, full_stream_control: bool = False) -> CapturePoolPlan:
    """Build the Stage 1b capture pool plan.

    Args:
        full_stream_control: When True, capture all four streams for all 15 pool decoders
            instead of storing the three control-only decoders as stream means.

    Returns:
        The capture pool plan covering all canonical arms and Stage 2 probe candidates.
    """
    if full_stream_control:
        all_decoders = tuple(sorted((*_FULL_STREAM_DECODERS, *_MEAN_ONLY_DECODERS)))
        return CapturePoolPlan(full_stream_decoders=all_decoders, mean_only_decoders=())
    return CapturePoolPlan(
        full_stream_decoders=_FULL_STREAM_DECODERS,
        mean_only_decoders=_MEAN_ONLY_DECODERS,
    )


def deduplicate_arms(arms: Sequence[FeatureSet]) -> tuple[FeatureSet, ...]:
    """Deduplicate arms on exact ordered slot and normalization identity.

    Args:
        arms: Ordered sequence of candidate feature sets.

    Returns:
        Tuple containing the first arm for each distinct ordered slot tuple.
    """
    seen: set[tuple[FeatureSlot, ...]] = set()
    unique: list[FeatureSet] = []
    for arm in arms:
        if arm.slots not in seen:
            seen.add(arm.slots)
            unique.append(arm)
    return tuple(unique)


__all__ = [
    "CANONICAL_ARMS",
    "DENSE_FFN_DECODER_INDICES",
    "DSA_DECODER_INDICES",
    "HC_MULT",
    "HIDDEN_SIZE",
    "NUM_DECODER_LAYERS",
    "VOCAB_SIZE",
    "CapturePoolPlan",
    "FeatureSet",
    "FeatureSlot",
    "StreamMode",
    "build_capture_pool_plan",
    "deduplicate_arms",
]
