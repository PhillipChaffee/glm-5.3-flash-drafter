"""Anchor-weighted treatment effects with prompt families as the resampling unit."""

import math
import random
from collections.abc import Mapping

from glm_flash_drafter.objectives import BootstrapInterval

__all__ = ["paired_anchor_interval"]


def paired_anchor_interval(
    raw: Mapping[str, float],
    weighted: Mapping[str, float],
    eligible_counts: Mapping[str, int],
    *,
    resamples: int = 2000,
    seed: int = 42,
) -> BootstrapInterval:
    """Resample paired families and reweight by the number of eligible anchors in each draw.

    Args:
        raw: Raw-mean metric averaged within each prompt family.
        weighted: Usage-weighted metric averaged within each of the same prompt families.
        eligible_counts: Positive number of eligible anchors shared by both arms in each family.
        resamples: Number of family bootstrap replicates.
        seed: Seed for reproducible resampling.

    Returns:
        Anchor-weighted difference (weighted minus raw) and its 95% percentile interval.
    """
    if not raw or raw.keys() != weighted.keys() or raw.keys() != eligible_counts.keys():
        message = "Both arms must contain exactly the same non-empty set of prompt families."
        raise ValueError(message)
    if resamples < 1 or any(n <= 0 for n in eligible_counts.values()):
        message = "Bootstrap resamples and family anchor counts must be positive."
        raise ValueError(message)
    families = sorted(raw)
    counts = [eligible_counts[f] for f in families]
    differences = [(weighted[f] - raw[f]) * eligible_counts[f] for f in families]
    if not all(math.isfinite(delta) for delta in differences):
        message = "A prompt-family delta is not finite."
        raise ValueError(message)
    indices = range(len(families))
    rng = random.Random(seed)  # noqa: S311 - reproducible statistical resampling
    means = []
    for _ in range(resamples):
        draw = rng.choices(indices, k=len(families))
        means.append(sum(differences[i] for i in draw) / sum(counts[i] for i in draw))
    means.sort()

    def percentile(q: float) -> float:
        index = q * (resamples - 1)
        lo, hi = math.floor(index), math.ceil(index)
        return means[lo] + (means[hi] - means[lo]) * (index - lo)

    return BootstrapInterval(
        sum(differences) / sum(counts),
        percentile(0.025),
        percentile(0.975),
        len(families),
        resamples,
    )
