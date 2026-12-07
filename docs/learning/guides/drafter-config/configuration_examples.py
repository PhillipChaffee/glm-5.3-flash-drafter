"""Compute the configuration guide's illustrative arithmetic without model weights."""

# Standalone teaching scripts print results and use assertions as self-checks.
# ruff: noqa: INP001, S101, T201

from itertools import pairwise
from math import exp, isclose, log, sqrt

QUERY_VECTORS = ((1.0, 0.0), (0.0, 1.0))
KEY_MATRIX = ((1.0, 0.0), (0.0, 1.0))
VALUES = (10.0, 20.0)
ATTENTION_SCORES = tuple(
    tuple(
        sum(q * k for q, k in zip(query, key, strict=True)) / sqrt(len(query)) for key in KEY_MATRIX
    )
    for query in QUERY_VECTORS
)
ATTENTION_WEIGHTS: list[tuple[float, ...]] = []
for scores in ATTENTION_SCORES:
    exponentials = tuple(exp(score) for score in scores)
    ATTENTION_WEIGHTS.append(tuple(value / sum(exponentials) for value in exponentials))
WEIGHTED_VALUE_RESULTS = tuple(
    sum(weight * value for weight, value in zip(weights, VALUES, strict=True))
    for weights in ATTENTION_WEIGHTS
)

THETA = 10000
ROTATING_DIMENSIONS = 8
POSITION = 10
FREQUENCIES = tuple(
    THETA ** (-2 * pair / ROTATING_DIMENSIONS) for pair in range(ROTATING_DIMENSIONS // 2)
)
ANGLES = tuple(POSITION * frequency for frequency in FREQUENCIES)

TEACHER_PROBABILITIES = (0.8, 0.2)
DRAFT_PROBABILITIES = (0.6, 0.4)
PREDICTED_CONFIDENCE = 0.7
TEACHER_TOP_TOKEN = max(range(len(TEACHER_PROBABILITIES)), key=TEACHER_PROBABILITIES.__getitem__)
CROSS_ENTROPY = -log(DRAFT_PROBABILITIES[TEACHER_TOP_TOKEN])
TOTAL_VARIATION = 0.5 * sum(
    abs(teacher - draft)
    for teacher, draft in zip(TEACHER_PROBABILITIES, DRAFT_PROBABILITIES, strict=True)
)
DISTRIBUTION_OVERLAP = 1 - TOTAL_VARIATION
CONFIDENCE_LOSS = -(
    DISTRIBUTION_OVERLAP * log(PREDICTED_CONFIDENCE)
    + (1 - DISTRIBUTION_OVERLAP) * log(1 - PREDICTED_CONFIDENCE)
)
COMBINED_LOSS = 0.1 * CROSS_ENTROPY + 0.9 * TOTAL_VARIATION + 1.0 * CONFIDENCE_LOSS
POSITION_WEIGHTS = tuple(exp(-offset / 4) for offset in range(8))

if __name__ == "__main__":
    assert all(isclose(sum(weights), 1.0) for weights in ATTENTION_WEIGHTS)
    assert all(min(VALUES) < result < max(VALUES) for result in WEIGHTED_VALUE_RESULTS)
    assert isclose(sum(WEIGHTED_VALUE_RESULTS), sum(VALUES))
    assert isclose(TOTAL_VARIATION, 0.2)
    assert isclose(
        DISTRIBUTION_OVERLAP,
        sum(min(p, q) for p, q in zip(TEACHER_PROBABILITIES, DRAFT_PROBABILITIES, strict=True)),
    )
    assert all(left > right for left, right in pairwise(POSITION_WEIGHTS))
    print("weighted-value results ≈", [round(value, 3) for value in WEIGHTED_VALUE_RESULTS])
    print("RoPE frequencies:", [f"{value:g}" for value in FREQUENCIES])
    print("RoPE angles:", [f"{value:g}" for value in ANGLES])
    print(f"teacher-argmax cross-entropy ≈ {CROSS_ENTROPY:.6f}")
    print(f"total variation ≈ {TOTAL_VARIATION:.1f}")
    print(f"distribution overlap ≈ {DISTRIBUTION_OVERLAP:.1f}")
    print(f"confidence loss ≈ {CONFIDENCE_LOSS:.6f}")
    print(f"combined loss before position weighting ≈ {COMBINED_LOSS:.6f}")
    print("position weights ≈", [f"{value:.2f}" for value in POSITION_WEIGHTS])
