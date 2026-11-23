"""Approved Issue #3 true-TV objectives, S_tau acceptance proxy, and paired family bootstrap."""

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

BLOCK_SIZE = 8
CE_WEIGHT = 0.1
TV_WEIGHT = 0.9
CONF_WEIGHT = 1.0

_DECAY_SCALE = 4.0
_TV_HALF = 0.5


@dataclass(frozen=True)
class ProxyMetrics:
    """Per-anchor expected acceptance length proxy and per-position diagnostics.

    Attributes:
        s_tau: Mean expected accepted tokens per verification step across anchors
            (``1 + sum_k mean_a prod_{m=0..k} overlap[a][m]``).
        survival_by_pos: Mean cumulative acceptance survival probability at each draft position.
        mean_overlap_by_pos: Mean marginal token-distribution overlap at each draft position.
    """

    s_tau: float
    survival_by_pos: tuple[float, ...]
    mean_overlap_by_pos: tuple[float, ...]


@dataclass(frozen=True)
class LossSummary:
    """Decomposed Issue #3 training loss over a draft block.

    Attributes:
        token_loss: Decay-weighted CE + TV loss divided by the number of valid positions.
        conf_loss: Decay-weighted confidence-head binary cross-entropy divided by valid count.
        total_loss: Combined objective ``token_loss + CONF_WEIGHT * conf_loss``.
        valid_count: Number of unmasked positions contributing to the loss.
    """

    token_loss: float
    conf_loss: float
    total_loss: float
    valid_count: int


@dataclass(frozen=True)
class BootstrapInterval:
    """Paired family-level bootstrap confidence interval.

    Attributes:
        mean: Observed mean delta across prompt families.
        lower_bound: Lower percentile bound at ``alpha / 2``.
        upper_bound: Upper percentile bound at ``1 - alpha / 2``.
        num_families: Number of independent prompt families resampled.
        num_resamples: Number of bootstrap replicates drawn.
    """

    mean: float
    lower_bound: float
    upper_bound: float
    num_families: int
    num_resamples: int


def position_decay_weights(block_size: int = BLOCK_SIZE) -> tuple[float, ...]:
    """Return exponential position decay weights ``exp(-j / 4.0)`` for a draft block.

    Args:
        block_size: Number of draft positions in the block. Must be positive.

    Returns:
        Tuple of decay weights indexed by 0-based draft offset.
    """
    if block_size <= 0:
        message = f"block_size must be positive, got {block_size}."
        raise ValueError(message)
    return tuple(math.exp(-j / _DECAY_SCALE) for j in range(block_size))


def compute_tv_distance(
    teacher_probs: Sequence[float],
    draft_probs: Sequence[float],
) -> float:
    """Compute true total variation distance ``0.5 * sum(|p - q|)``.

    Args:
        teacher_probs: Target-model next-token probability distribution.
        draft_probs: Drafter next-token probability distribution aligned with ``teacher_probs``.

    Returns:
        Total variation distance in ``[0.0, 1.0]`` for normalized distributions.
    """
    if len(teacher_probs) != len(draft_probs):
        message = (
            "teacher_probs and draft_probs must have the same length, "
            f"got {len(teacher_probs)} and {len(draft_probs)}."
        )
        raise ValueError(message)
    if not teacher_probs:
        message = "Probability distributions must be non-empty."
        raise ValueError(message)
    return _TV_HALF * sum(abs(p - q) for p, q in zip(teacher_probs, draft_probs, strict=True))


def compute_anchor_acceptance_proxy(
    overlaps_by_anchor: Sequence[Sequence[float]],
) -> ProxyMetrics:
    """Compute the per-anchor ``S_tau`` acceptance proxy before averaging across anchors.

    For each anchor ``a`` and draft position ``k``, cumulative survival is
    ``prod_{m=0..k} overlap[a][m]``, and the anchor's expected accepted length is
    ``1.0 + sum_{k=0..K-1} survival[a][k]``.

    Args:
        overlaps_by_anchor: Non-empty sequence of equal-length per-position overlap sequences
            ``1 - TV(p_target, p_draft)`` for each verification anchor.

    Returns:
        Aggregated ``ProxyMetrics`` averaged across all anchors.
    """
    if not overlaps_by_anchor:
        message = "overlaps_by_anchor must be non-empty."
        raise ValueError(message)

    block_size = len(overlaps_by_anchor[0])
    if block_size == 0:
        message = "Each anchor overlap sequence must be non-empty."
        raise ValueError(message)

    survival_sums = [0.0] * block_size
    overlap_sums = [0.0] * block_size
    anchor_s_tau_sum = 0.0

    for anchor_idx, anchor_overlaps in enumerate(overlaps_by_anchor):
        if len(anchor_overlaps) != block_size:
            message = (
                "All anchors must have the same length, "
                f"expected {block_size} but anchor {anchor_idx} had {len(anchor_overlaps)}."
            )
            raise ValueError(message)
        cumulative_survival = 1.0
        anchor_expected = 1.0
        for pos, overlap in enumerate(anchor_overlaps):
            cumulative_survival *= overlap
            survival_sums[pos] += cumulative_survival
            overlap_sums[pos] += overlap
            anchor_expected += cumulative_survival
        anchor_s_tau_sum += anchor_expected

    num_anchors = len(overlaps_by_anchor)
    return ProxyMetrics(
        s_tau=anchor_s_tau_sum / num_anchors,
        survival_by_pos=tuple(total / num_anchors for total in survival_sums),
        mean_overlap_by_pos=tuple(total / num_anchors for total in overlap_sums),
    )


def compute_weighted_loss_components(
    ce_per_pos: Sequence[float],
    tv_per_pos: Sequence[float],
    conf_bce_per_pos: Sequence[float],
    valid_mask: Sequence[int | bool],
) -> LossSummary:
    """Compute the Issue #3 weighted CE + TV token loss and confidence BCE loss.

    Both ``token_loss`` and ``conf_loss`` apply ``exp(-j / 4.0)`` position decay weights and
    divide the weighted sum over valid positions by the count of valid positions (not the sum of
    decay weights).

    Args:
        ce_per_pos: Per-position cross-entropy values.
        tv_per_pos: Per-position total variation distance values.
        conf_bce_per_pos: Per-position confidence-head binary cross-entropy values.
        valid_mask: Per-position truthy mask indicating supervised positions.

    Returns:
        ``LossSummary`` with ``token_loss``, ``conf_loss``, ``total_loss``, and ``valid_count``.
    """
    block_size = len(ce_per_pos)
    if (
        len(tv_per_pos) != block_size
        or len(conf_bce_per_pos) != block_size
        or len(valid_mask) != block_size
    ):
        message = "All per-position loss sequences and valid_mask must have the same length."
        raise ValueError(message)
    if block_size == 0:
        message = "Per-position loss sequences must be non-empty."
        raise ValueError(message)

    weights = position_decay_weights(block_size)
    token_numerator = 0.0
    conf_numerator = 0.0
    valid_count = 0

    for weight, ce_val, tv_val, conf_val, is_valid in zip(
        weights, ce_per_pos, tv_per_pos, conf_bce_per_pos, valid_mask, strict=True
    ):
        if is_valid:
            token_numerator += weight * (CE_WEIGHT * ce_val + TV_WEIGHT * tv_val)
            conf_numerator += weight * conf_val
            valid_count += 1

    if valid_count == 0:
        return LossSummary(token_loss=0.0, conf_loss=0.0, total_loss=0.0, valid_count=0)

    token_loss = token_numerator / valid_count
    conf_loss = conf_numerator / valid_count
    total_loss = token_loss + CONF_WEIGHT * conf_loss
    return LossSummary(
        token_loss=token_loss,
        conf_loss=conf_loss,
        total_loss=total_loss,
        valid_count=valid_count,
    )


def _linear_quantile(sorted_values: Sequence[float], probability: float) -> float:
    index = probability * (len(sorted_values) - 1)
    lower_idx = math.floor(index)
    upper_idx = math.ceil(index)
    if lower_idx == upper_idx:
        return sorted_values[lower_idx]
    fraction = index - lower_idx
    return sorted_values[lower_idx] * (1.0 - fraction) + sorted_values[upper_idx] * fraction


def paired_family_bootstrap(
    deltas_by_family: Mapping[str, float],
    num_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapInterval:
    """Compute a deterministic percentile bootstrap interval over paired family deltas.

    Family keys are sorted before resampling so results do not depend on mapping insertion order.

    Args:
        deltas_by_family: Non-empty mapping from prompt family identifier to paired metric delta.
        num_resamples: Number of bootstrap resamples to draw. Must be positive.
        alpha: Two-sided significance level in ``(0, 1)``.
        seed: Seed for ``random.Random``.

    Returns:
        ``BootstrapInterval`` containing observed mean and ``[alpha / 2, 1 - alpha / 2]`` bounds.
    """
    if not deltas_by_family:
        message = "deltas_by_family must be non-empty."
        raise ValueError(message)
    if num_resamples <= 0:
        message = f"num_resamples must be positive, got {num_resamples}."
        raise ValueError(message)
    if not 0.0 < alpha < 1.0:
        message = f"alpha must lie strictly between 0 and 1, got {alpha}."
        raise ValueError(message)

    ordered_deltas = [deltas_by_family[key] for key in sorted(deltas_by_family)]
    num_families = len(ordered_deltas)
    observed_mean = sum(ordered_deltas) / num_families

    rng = random.Random(seed)  # noqa: S311
    resample_means = sorted(
        sum(rng.choices(ordered_deltas, k=num_families)) / num_families
        for _ in range(num_resamples)
    )

    half_alpha = alpha / 2.0
    return BootstrapInterval(
        mean=observed_mean,
        lower_bound=_linear_quantile(resample_means, half_alpha),
        upper_bound=_linear_quantile(resample_means, 1.0 - half_alpha),
        num_families=num_families,
        num_resamples=num_resamples,
    )


__all__ = [
    "BLOCK_SIZE",
    "CE_WEIGHT",
    "CONF_WEIGHT",
    "TV_WEIGHT",
    "BootstrapInterval",
    "LossSummary",
    "ProxyMetrics",
    "compute_anchor_acceptance_proxy",
    "compute_tv_distance",
    "compute_weighted_loss_components",
    "paired_family_bootstrap",
    "position_decay_weights",
]
