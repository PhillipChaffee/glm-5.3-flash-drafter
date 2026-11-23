"""Stage 2 anchor-conditioned probe helpers and batch-parallel greedy feature selector."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from glm_flash_drafter.features import HIDDEN_SIZE, VOCAB_SIZE, FeatureSet, FeatureSlot
from glm_flash_drafter.objectives import paired_family_bootstrap

_INDIVIDUAL_STREAMS: frozenset[str] = frozenset({"stream_0", "stream_1", "stream_2", "stream_3"})
_FLAT_CURVE_ATOL = 1e-12

type BatchScorer = Callable[[Sequence[tuple[FeatureSlot, ...]]], Sequence[CandidateEval]]


@dataclass(frozen=True)
class ProbeConfig:
    """Configuration for Stage 2 anchor-conditioned bottleneck probes.

    Attributes:
        bottleneck_rank: Bottleneck projection dimension before horizon expansion.
        horizons: Number of future draft positions predicted from each anchor.
        chunk_size_anchors: Anchor micro-batch size for memory-bounded logit evaluation.
        seeds: Random seeds averaged per candidate evaluation.
        coarse_top_k: Optional candidate cap applied after single-slot screening.
        vocab_size: Frozen target vocabulary size used by the shared output head.
    """

    bottleneck_rank: int = 256
    horizons: int = 8
    chunk_size_anchors: int = 64
    seeds: tuple[int, ...] = (42, 43, 44)
    coarse_top_k: int | None = None
    vocab_size: int = VOCAB_SIZE

    def __post_init__(self) -> None:
        """Validate positive probe dimensions, seeds, and vocabulary size."""
        if self.bottleneck_rank <= 0:
            message = f"bottleneck_rank must be positive, got {self.bottleneck_rank}."
            raise ValueError(message)
        if self.horizons <= 0:
            message = f"horizons must be positive, got {self.horizons}."
            raise ValueError(message)
        if self.chunk_size_anchors <= 0:
            message = f"chunk_size_anchors must be positive, got {self.chunk_size_anchors}."
            raise ValueError(message)
        if not self.seeds:
            message = "seeds must be non-empty."
            raise ValueError(message)
        if self.coarse_top_k is not None and self.coarse_top_k <= 0:
            message = f"coarse_top_k must be positive when set, got {self.coarse_top_k}."
            raise ValueError(message)
        if self.vocab_size <= 0:
            message = f"vocab_size must be positive, got {self.vocab_size}."
            raise ValueError(message)


@dataclass(frozen=True)
class GreedySelectionPolicy:
    """Width budget, bootstrap stopping rule, and swap policy for greedy selection.

    Attributes:
        max_width_units: Maximum total hidden-size width units allowed in the feature set.
        min_width_units: Minimum width units selected before early stopping can trigger.
        min_lcb_gain: Minimum paired-family bootstrap lower confidence bound gain required.
        enable_one_for_one_swap: Whether to run a final batch-parallel 1-for-1 swap pass.
        bootstrap_resamples: Number of bootstrap replicates for paired family LCB.
        bootstrap_alpha: Two-sided significance level for paired family bootstrap.
        bootstrap_seed: Deterministic seed for paired family bootstrap resampling.
    """

    max_width_units: int = 5
    min_width_units: int = 3
    min_lcb_gain: float = 0.01
    enable_one_for_one_swap: bool = True
    bootstrap_resamples: int = 2000
    bootstrap_alpha: float = 0.05
    bootstrap_seed: int = 42

    def __post_init__(self) -> None:
        """Validate width bounds, gain threshold, and bootstrap settings."""
        if self.max_width_units <= 0:
            message = f"max_width_units must be positive, got {self.max_width_units}."
            raise ValueError(message)
        if not 1 <= self.min_width_units <= self.max_width_units:
            message = (
                f"min_width_units must lie in [1, {self.max_width_units}], "
                f"got {self.min_width_units}."
            )
            raise ValueError(message)
        if self.min_lcb_gain < 0.0:
            message = f"min_lcb_gain must be non-negative, got {self.min_lcb_gain}."
            raise ValueError(message)
        if self.bootstrap_resamples <= 0:
            message = f"bootstrap_resamples must be positive, got {self.bootstrap_resamples}."
            raise ValueError(message)
        if not 0.0 < self.bootstrap_alpha < 1.0:
            message = f"bootstrap_alpha must lie strictly in (0, 1), got {self.bootstrap_alpha}."
            raise ValueError(message)


@dataclass(frozen=True)
class CandidateEval:
    """Evaluated Stage 2 probe score for one candidate feature subset.

    Attributes:
        s_tau: Aggregate ``S_tau`` expected acceptance length proxy.
        family_scores: Per-prompt-family ``S_tau`` scores used for paired bootstrap LCB.
    """

    s_tau: float
    family_scores: Mapping[str, float]

    def __post_init__(self) -> None:
        """Validate that per-family scores are non-empty."""
        if not self.family_scores:
            message = "family_scores must be non-empty."
            raise ValueError(message)


@dataclass(frozen=True)
class GreedySelectionResult:
    """Final selected feature slots and trace from batch-parallel greedy selection.

    Attributes:
        selected_slots: Ordered feature slots chosen by greedy forward search and optional swap.
        best_eval: Evaluation of ``selected_slots``.
        rounds_completed: Number of forward selection rounds that added a slot.
        swap_applied: Whether the optional 1-for-1 swap pass replaced a slot.
        lcb_gains_by_round: Paired bootstrap LCB gains recorded for each accepted extension or swap.
    """

    selected_slots: tuple[FeatureSlot, ...]
    best_eval: CandidateEval
    rounds_completed: int
    swap_applied: bool
    lcb_gains_by_round: tuple[float, ...]

    @property
    def total_width_units(self) -> int:
        """Return total hidden-size width units across all selected slots."""
        return sum(slot.width_units for slot in self.selected_slots)

    def to_feature_set(self, name: str = "C") -> FeatureSet:
        """Convert the selected slots into a canonical ``FeatureSet``."""
        return FeatureSet(name=name, slots=self.selected_slots)


def estimate_probe_params(
    feature_dim: int,
    bottleneck_rank: int = 256,
    horizons: int = 8,
) -> int:
    """Return trainable parameter count for an anchor-conditioned bottleneck probe.

    The probe concatenates the candidate feature vector (``feature_dim``) with the anchor
    token embedding (``HIDDEN_SIZE``), projects into ``bottleneck_rank``, and expands into
    ``horizons * HIDDEN_SIZE`` before the frozen target LM head.

    Args:
        feature_dim: Total concatenated input feature dimension. Must be positive.
        bottleneck_rank: Bottleneck hidden dimension. Must be positive.
        horizons: Number of future draft positions predicted. Must be positive.

    Returns:
        Exact trainable weight count ``(feature_dim + HIDDEN_SIZE) * bottleneck_rank
        + bottleneck_rank * horizons * HIDDEN_SIZE``.
    """
    if feature_dim <= 0:
        message = f"feature_dim must be positive, got {feature_dim}."
        raise ValueError(message)
    if bottleneck_rank <= 0:
        message = f"bottleneck_rank must be positive, got {bottleneck_rank}."
        raise ValueError(message)
    if horizons <= 0:
        message = f"horizons must be positive, got {horizons}."
        raise ValueError(message)
    return (feature_dim + HIDDEN_SIZE) * bottleneck_rank + bottleneck_rank * (
        horizons * HIDDEN_SIZE
    )


def align_anchor_probe_positions(
    anchor_pos: int,
    seq_len: int,
    horizons: int = 8,
) -> tuple[int, int, tuple[int, ...]]:
    """Align feature, anchor token, and teacher-logit positions for an anchor probe.

    At anchor position ``a``, the probe reads context features from ``a - 1`` and the anchor
    token embedding from ``a``, predicting the teacher next-token distributions at positions
    ``(a, a + 1, ..., a + horizons - 1)``.

    Args:
        anchor_pos: Sequence index of the anchor token. Must satisfy ``anchor_pos >= 1``.
        seq_len: Total sequence length. Must satisfy ``anchor_pos + horizons <= seq_len``.
        horizons: Number of future draft positions predicted. Must be positive.

    Returns:
        Tuple ``(feature_pos, anchor_token_pos, target_positions)``.
    """
    if horizons <= 0:
        message = f"horizons must be positive, got {horizons}."
        raise ValueError(message)
    if seq_len <= 0:
        message = f"seq_len must be positive, got {seq_len}."
        raise ValueError(message)
    if anchor_pos < 1:
        message = f"anchor_pos must be at least 1, got {anchor_pos}."
        raise ValueError(message)
    if anchor_pos + horizons > seq_len:
        message = f"anchor_pos + horizons ({anchor_pos + horizons}) exceeds seq_len ({seq_len})."
        raise ValueError(message)
    return (anchor_pos - 1, anchor_pos, tuple(range(anchor_pos, anchor_pos + horizons)))


def is_redundant_slot_addition(
    selected: Sequence[FeatureSlot],
    candidate: FeatureSlot,
) -> bool:
    """Return whether adding ``candidate`` is linearly redundant with ``selected``.

    A candidate is redundant if it is already selected, if it combines ``concat4`` with any
    other slot at the same decoder, or if adding it would produce ``raw_mean`` alongside all
    four individual streams at the same decoder in any order.

    Args:
        selected: Currently selected feature slots.
        candidate: Candidate slot being considered for addition.

    Returns:
        ``True`` if adding ``candidate`` creates linear redundancy or duplicates a slot.
    """
    if candidate in selected:
        return True
    same_decoder_modes = {
        slot.stream_mode for slot in selected if slot.decoder_index == candidate.decoder_index
    }
    if candidate.stream_mode == "concat4":
        return bool(same_decoder_modes)
    if "concat4" in same_decoder_modes:
        return True
    combined = same_decoder_modes | {candidate.stream_mode}
    return "raw_mean" in combined and _INDIVIDUAL_STREAMS.issubset(combined)


def _score_batch(
    batch_scorer: BatchScorer,
    subsets: Sequence[tuple[FeatureSlot, ...]],
) -> tuple[CandidateEval, ...]:
    evals = tuple(batch_scorer(subsets))
    if len(evals) != len(subsets):
        message = f"batch_scorer returned {len(evals)} evaluations for {len(subsets)} subsets."
        raise ValueError(message)
    return evals


def _compute_paired_lcb(
    baseline: CandidateEval,
    candidate: CandidateEval,
    policy: GreedySelectionPolicy,
) -> float:
    if set(baseline.family_scores) != set(candidate.family_scores):
        message = "baseline and candidate family_scores must contain the same family keys."
        raise ValueError(message)
    deltas = {
        family: candidate.family_scores[family] - baseline.family_scores[family]
        for family in baseline.family_scores
    }
    interval = paired_family_bootstrap(
        deltas,
        num_resamples=policy.bootstrap_resamples,
        alpha=policy.bootstrap_alpha,
        seed=policy.bootstrap_seed,
    )
    return interval.lower_bound


def _feasible_extensions(
    selected: tuple[FeatureSlot, ...],
    candidates: tuple[FeatureSlot, ...],
    max_width_units: int,
) -> tuple[tuple[FeatureSlot, ...], ...]:
    current_width = sum(slot.width_units for slot in selected)
    return tuple(
        (*selected, cand)
        for cand in candidates
        if not is_redundant_slot_addition(selected, cand)
        and current_width + cand.width_units <= max_width_units
    )


def _feasible_swaps(
    selected: tuple[FeatureSlot, ...],
    candidates: tuple[FeatureSlot, ...],
    max_width_units: int,
) -> tuple[tuple[FeatureSlot, ...], ...]:
    swaps: list[tuple[FeatureSlot, ...]] = []
    for idx, current_slot in enumerate(selected):
        without_idx = selected[:idx] + selected[idx + 1 :]
        base_width = sum(slot.width_units for slot in without_idx)
        for cand in candidates:
            if cand == current_slot or is_redundant_slot_addition(without_idx, cand):
                continue
            if base_width + cand.width_units > max_width_units:
                continue
            swaps.append((*selected[:idx], cand, *selected[idx + 1 :]))
    return tuple(swaps)


def _pick_best_extension(
    baseline: CandidateEval,
    subsets: Sequence[tuple[FeatureSlot, ...]],
    evals: Sequence[CandidateEval],
    policy: GreedySelectionPolicy,
) -> tuple[tuple[FeatureSlot, ...], CandidateEval, float]:
    scored = [
        (subset, ev, _compute_paired_lcb(baseline, ev, policy))
        for subset, ev in zip(subsets, evals, strict=True)
    ]
    return max(scored, key=lambda item: (item[2], item[1].s_tau))


def _run_one_for_one_swap(
    selected: tuple[FeatureSlot, ...],
    current_eval: CandidateEval,
    candidates: tuple[FeatureSlot, ...],
    batch_scorer: BatchScorer,
    policy: GreedySelectionPolicy,
) -> tuple[tuple[FeatureSlot, ...], CandidateEval, float | None]:
    swaps = _feasible_swaps(selected, candidates, policy.max_width_units)
    if not swaps:
        return selected, current_eval, None
    swap_evals = _score_batch(batch_scorer, swaps)
    best_swap, best_swap_eval, best_swap_lcb = _pick_best_extension(
        current_eval, swaps, swap_evals, policy
    )
    if best_swap_lcb >= policy.min_lcb_gain:
        return best_swap, best_swap_eval, best_swap_lcb
    return selected, current_eval, None


def _run_forward_greedy_rounds(
    unique_candidates: tuple[FeatureSlot, ...],
    batch_scorer: BatchScorer,
    policy: GreedySelectionPolicy,
) -> tuple[tuple[FeatureSlot, ...], CandidateEval | None, int, list[float]]:
    selected: tuple[FeatureSlot, ...] = ()
    current_eval: CandidateEval | None = None
    rounds_completed = 0
    lcb_gains: list[float] = []

    while sum(slot.width_units for slot in selected) < policy.max_width_units:
        extensions = _feasible_extensions(selected, unique_candidates, policy.max_width_units)
        if not extensions:
            break
        evals = _score_batch(batch_scorer, extensions)
        if current_eval is None:
            selected, current_eval = max(
                zip(extensions, evals, strict=True),
                key=lambda item: item[1].s_tau,
            )
            rounds_completed += 1
            continue

        best_subset, best_eval, best_lcb = _pick_best_extension(
            current_eval, extensions, evals, policy
        )
        current_width = sum(slot.width_units for slot in selected)
        if current_width >= policy.min_width_units and best_lcb < policy.min_lcb_gain:
            break
        selected = best_subset
        current_eval = best_eval
        rounds_completed += 1
        lcb_gains.append(best_lcb)

    return selected, current_eval, rounds_completed, lcb_gains


def run_greedy_feature_selection(
    candidates: Sequence[FeatureSlot],
    batch_scorer: BatchScorer,
    policy: GreedySelectionPolicy | None = None,
) -> GreedySelectionResult:
    """Select an ordered feature set via batch-parallel forward greedy search.

    Each round submits all non-redundant, width-feasible extensions in a single
    ``batch_scorer`` call so remote callers can fan evaluations out across GPUs.

    Args:
        candidates: Candidate feature slots to screen. Must be non-empty.
        batch_scorer: Callable scoring a batch of candidate slot tuples in one round.
        policy: Width budget, bootstrap LCB stopping threshold, and swap configuration.

    Returns:
        ``GreedySelectionResult`` containing the selected slots, final evaluation, and trace.
    """
    if not candidates:
        message = "candidates must be non-empty."
        raise ValueError(message)
    active_policy = policy if policy is not None else GreedySelectionPolicy()
    unique_candidates = tuple(dict.fromkeys(candidates))

    selected, current_eval, rounds_completed, lcb_gains = _run_forward_greedy_rounds(
        unique_candidates, batch_scorer, active_policy
    )
    if current_eval is None:
        message = "No candidate slot fits within max_width_units."
        raise ValueError(message)

    swap_applied = False
    if active_policy.enable_one_for_one_swap:
        selected, current_eval, swap_lcb = _run_one_for_one_swap(
            selected, current_eval, unique_candidates, batch_scorer, active_policy
        )
        if swap_lcb is not None:
            swap_applied = True
            lcb_gains.append(swap_lcb)

    return GreedySelectionResult(
        selected_slots=selected,
        best_eval=current_eval,
        rounds_completed=rounds_completed,
        swap_applied=swap_applied,
        lcb_gains_by_round=tuple(lcb_gains),
    )


def compute_elsi_diagnostic(
    scores_by_decoder: Mapping[int, float],
    *,
    higher_is_better: bool = True,
) -> dict[int, float]:
    """Compute the non-gating Early-Layer Saturation Index (ELSI) across decoder depth.

    Normalizes each decoder's probe score into ``[0.0, 1.0]`` relative to the minimum and
    peak scores along the depth curve so callers can inspect how quickly probe quality
    saturates with depth.

    Args:
        scores_by_decoder: Non-empty mapping from decoder index to layer-wise probe score
            (such as ``S_tau`` or total variation distance).
        higher_is_better: Set to ``True`` for metrics like ``S_tau`` and ``False`` for error
            metrics like total variation distance.

    Returns:
        Dictionary ordered by ascending decoder index mapping each decoder to its
        normalized saturation score in ``[0.0, 1.0]`` (``1.0`` at peak or for a flat curve).
    """
    if not scores_by_decoder:
        message = "scores_by_decoder must be non-empty."
        raise ValueError(message)

    ordered_decoders = sorted(scores_by_decoder)
    sign = 1.0 if higher_is_better else -1.0
    oriented_scores = [sign * scores_by_decoder[decoder] for decoder in ordered_decoders]
    baseline = min(oriented_scores)
    peak = max(oriented_scores)
    span = peak - baseline

    if math.isclose(span, 0.0, abs_tol=_FLAT_CURVE_ATOL):
        return dict.fromkeys(ordered_decoders, 1.0)
    return {
        decoder: (score - baseline) / span
        for decoder, score in zip(ordered_decoders, oriented_scores, strict=True)
    }


__all__ = [
    "BatchScorer",
    "CandidateEval",
    "GreedySelectionPolicy",
    "GreedySelectionResult",
    "ProbeConfig",
    "align_anchor_probe_positions",
    "compute_elsi_diagnostic",
    "estimate_probe_params",
    "is_redundant_slot_addition",
    "run_greedy_feature_selection",
]
