"""Trace saved P/A/B/C alignment and count retained target means without a model."""

# Standalone teaching scripts print results and use assertions as self-checks.
# ruff: noqa: INP001, S101, T201

# P abbreviates the entire recorded prefix, not a literal vocabulary token.
PREFIX = ("P",)
RESPONSE = ("A", "B", "C")
RECORDED = PREFIX + RESPONSE
ALIGNMENT = tuple(
    (
        " ".join(RECORDED[:position]),
        RECORDED[position],
        " ".join(RECORDED[position:]),
    )
    for position in range(len(PREFIX), len(RECORDED))
)

COMPLETED_BLOCKS = tuple(range(1, 46))
CONTEXT_BOUNDARIES = (20, 28, 32, 36, 40, 44)
RAW_TEACHER_BOUNDARY = 45
HIDDEN_WIDTH = 4096
CONTROL_RETAINED_BOUNDARIES = (*CONTEXT_BOUNDARIES, RAW_TEACHER_BOUNDARY)
RETENTION_ROWS = tuple(
    (name, len(COMPLETED_BLOCKS), len(boundaries), len(boundaries) * HIDDEN_WIDTH)
    for name, boundaries in (
        ("Six context features + raw teacher state", CONTROL_RETAINED_BOUNDARIES),
        ("All completed-block means", COMPLETED_BLOCKS),
    )
)

if __name__ == "__main__":
    assert len(ALIGNMENT) == len(RESPONSE)
    assert ALIGNMENT[1] == ("P A", "B", "B C")
    assert RAW_TEACHER_BOUNDARY not in CONTEXT_BOUNDARIES
    assert set(CONTROL_RETAINED_BOUNDARIES) <= set(COMPLETED_BLOCKS)
    assert tuple(row[1:] for row in RETENTION_ROWS) == ((45, 7, 28672), (45, 45, 184320))
    print("Visible prefix | Next-token position | Hidden suffix")
    for row in ALIGNMENT:
        print(" | ".join(row))
    print("Capture choice | Blocks executed | Means saved | Elements saved per position")
    for retention_row in RETENTION_ROWS:
        print(" | ".join(str(value) for value in retention_row))
