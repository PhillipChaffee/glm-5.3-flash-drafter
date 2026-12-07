"""Show feature concatenation and a chosen context projection with integer arithmetic."""

# Standalone teaching scripts print results and use assertions as self-checks.
# ruff: noqa: INP001, S101, T201

FEATURE_LABELS = (5, 23, 35)
CONTEXT_FEATURES = (
    ((1, 2), (3, 4)),
    ((5, 6), (7, 8)),
    ((9, 10), (11, 12)),
)
TOKEN_POSITIONS = len(CONTEXT_FEATURES[0])
FEATURE_WIDTH = len(CONTEXT_FEATURES[0][0])
CONCATENATED_FEATURES = tuple(
    tuple(value for feature in CONTEXT_FEATURES for value in feature[position])
    for position in range(TOKEN_POSITIONS)
)
# Rows match input elements; columns match output elements in this teaching matrix.
CONTEXT_PROJECTION = ((1, 0), (0, 1), (1, 1), (0, -1), (-1, 0), (1, 2))
PROJECTED_FEATURES = tuple(
    tuple(
        sum(value * weight for value, weight in zip(row, column, strict=True))
        for column in zip(*CONTEXT_PROJECTION, strict=True)
    )
    for row in CONCATENATED_FEATURES
)

EAGLE_BLOCK_COUNT = 32
EAGLE_COMPLETED_BOUNDARIES = (2, EAGLE_BLOCK_COUNT // 2, EAGLE_BLOCK_COUNT - 3)
EAGLE_PRECEDING_BLOCK_INDICES = tuple(boundary - 1 for boundary in EAGLE_COMPLETED_BOUNDARIES)

if __name__ == "__main__":
    assert all(len(feature) == TOKEN_POSITIONS for feature in CONTEXT_FEATURES)
    assert all(len(row) == FEATURE_WIDTH for feature in CONTEXT_FEATURES for row in feature)
    assert all(len(row) == len(FEATURE_LABELS) * FEATURE_WIDTH for row in CONCATENATED_FEATURES)
    assert CONCATENATED_FEATURES == ((1, 2, 5, 6, 9, 10), (3, 4, 7, 8, 11, 12))
    assert PROJECTED_FEATURES == ((7, 21), (11, 27))
    assert EAGLE_COMPLETED_BOUNDARIES == (2, 16, 29)
    assert EAGLE_PRECEDING_BLOCK_INDICES == (1, 15, 28)
    print(f"feature labels = {FEATURE_LABELS}")
    print(f"concatenated features = {CONCATENATED_FEATURES}")
    print(f"projected features = {PROJECTED_FEATURES}")
    print(f"EAGLE-3 completed boundaries for 32 blocks = {EAGLE_COMPLETED_BOUNDARIES}")
    print(f"preceding zero-based block indices = {EAGLE_PRECEDING_BLOCK_INDICES}")
