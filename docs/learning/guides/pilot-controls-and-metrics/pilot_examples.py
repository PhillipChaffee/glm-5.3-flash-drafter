"""Compute the guide's top-p and verification counts without sampling a model."""

# Standalone teaching scripts print results and use assertions as self-checks.
# ruff: noqa: INP001, S101, T201

from fractions import Fraction
from itertools import accumulate

TOKENS = ("A", "B", "C", "D")
PROBABILITIES = tuple(Fraction(value, 100) for value in (60, 25, 10, 5))
CUMULATIVE = tuple(accumulate(PROBABILITIES))
THRESHOLDS = (Fraction(95, 100), Fraction(80, 100), Fraction(1))
CANDIDATES: dict[Fraction, tuple[str, ...]] = {}
RENORMALIZED: dict[Fraction, tuple[Fraction, ...]] = {}
for threshold in THRESHOLDS:
    count = next(index + 1 for index, mass in enumerate(CUMULATIVE) if mass >= threshold)
    CANDIDATES[threshold] = TOKENS[:count]
    retained_mass = sum(PROBABILITIES[:count])
    RENORMALIZED[threshold] = tuple(value / retained_mass for value in PROBABILITIES[:count])

# B is a supplied illustrative sampling outcome, not a model-generated token.
CURRENT_PREFIX = ("P", "A")
SELECTED_LABEL = "B"
APPENDED_PREFIX = (*CURRENT_PREFIX, SELECTED_LABEL)

SUBMITTED = tuple("ABCDEFGH")
FIRST_REJECTION = 3
CORRECTION = "X"
BONUS = "I"
ACCEPTED = SUBMITTED[:FIRST_REJECTION]
RETAINED = (*ACCEPTED, CORRECTION)
DRAFT_TOKEN_ACCEPTANCE_FRACTION = Fraction(len(ACCEPTED), len(SUBMITTED))
VERIFICATION_PROGRESS = len(RETAINED)
FULL_ACCEPT_PROGRESS = len((*SUBMITTED, BONUS))
SYNTHETIC_INPUT_BLOCK_LENGTH = 8
VERIFICATION_LENGTHS = (8, 4)
VERIFICATION_LENGTH_ROWS = tuple(
    (
        SYNTHETIC_INPUT_BLOCK_LENGTH,
        len(SUBMITTED),
        length,
        1 + length,
        Fraction(len(ACCEPTED), length),
        VERIFICATION_PROGRESS,
    )
    for length in VERIFICATION_LENGTHS
)

if __name__ == "__main__":
    assert sum(PROBABILITIES) == 1
    assert tuple(sorted(PROBABILITIES, reverse=True)) == PROBABILITIES
    assert CANDIDATES[Fraction(95, 100)] == ("A", "B", "C")
    assert CANDIDATES[Fraction(80, 100)] == ("A", "B")
    assert CANDIDATES[Fraction(1)] == TOKENS
    assert all(sum(values) == 1 for values in RENORMALIZED.values())
    assert SELECTED_LABEL in CANDIDATES[Fraction(95, 100)]
    assert APPENDED_PREFIX == ("P", "A", "B")
    assert RETAINED == ("A", "B", "C", "X")
    assert Fraction(3, 8) == DRAFT_TOKEN_ACCEPTANCE_FRACTION
    assert all(length > FIRST_REJECTION for length in VERIFICATION_LENGTHS)
    assert tuple(row[3] for row in VERIFICATION_LENGTH_ROWS) == (9, 5)
    for threshold in THRESHOLDS:
        candidates = "/".join(CANDIDATES[threshold])
        probabilities = ", ".join(f"{float(value):.4%}" for value in RENORMALIZED[threshold])
        print(f"top-p {float(threshold):.2f}: {candidates}; probabilities ≈ {probabilities}")
    print(f"submitted draft tokens: {len(SUBMITTED)}")
    print(f"accepted draft tokens: {len(ACCEPTED)}")
    print(f"draft-token acceptance fraction: {float(DRAFT_TOKEN_ACCEPTANCE_FRACTION):.1%}")
    print(f"verification progress: {VERIFICATION_PROGRESS}")
    print(f"full-accept verification progress with bonus: {FULL_ACCEPT_PROGRESS}")
    print(f"prefix after the supplied selection: {' '.join(APPENDED_PREFIX)}")
    print("Input rows | Proposed tokens | Submitted tokens | Verifier rows | Acceptance | Progress")
    for (
        inputs,
        proposed,
        submitted,
        verifier_rows,
        acceptance,
        progress,
    ) in VERIFICATION_LENGTH_ROWS:
        print(
            f"{inputs} | {proposed} | {submitted} | {verifier_rows} | {acceptance:.1%} | {progress}"
        )
