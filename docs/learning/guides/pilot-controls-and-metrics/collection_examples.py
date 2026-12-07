"""Count response collection, offline example visits, updates, and quota time."""

# Standalone teaching scripts print results and use assertions as self-checks.
# ruff: noqa: INP001, S101, T201

from fractions import Fraction

DISTINCT_PROMPTS = 2
RESPONSES_PER_PROMPT = 10
SAVED_EXAMPLES = DISTINCT_PROMPTS * RESPONSES_PER_PROMPT
EPOCHS = (3, 10)
EXAMPLE_VISITS = tuple(SAVED_EXAMPLES * epochs for epochs in EPOCHS)
COLLECTION_REQUESTS = SAVED_EXAMPLES
ADDITIONAL_GENERATION_REQUESTS = 0
ADDITIONAL_REPLAY_CALLS = 0

LOCAL_TRAINING_BATCH_SIZE = 5
ACCUMULATION_PASSES = 2
DATA_PARALLEL_WORKERS = 2
EFFECTIVE_BATCH_SIZE = LOCAL_TRAINING_BATCH_SIZE * ACCUMULATION_PASSES * DATA_PARALLEL_WORKERS
COMPARISON_BATCH_SIZES = (LOCAL_TRAINING_BATCH_SIZE * DATA_PARALLEL_WORKERS, EFFECTIVE_BATCH_SIZE)
FIXED_EXAMPLE_VISITS = EXAMPLE_VISITS[0]
FIXED_UPDATES = 3
BATCH_ROWS = tuple(
    (batch, FIXED_EXAMPLE_VISITS // batch, FIXED_UPDATES * batch)
    for batch in COMPARISON_BATCH_SIZES
)

REQUESTS_PER_MINUTE = 20
INPUT_TOKENS_PER_MINUTE = 100_000
OUTPUT_TOKENS_PER_MINUTE = 15_000
INPUT_TOKENS_PER_REQUEST = 1000
COLLECTION_CASES = ((1000, 2000), (1000, 8000), (10_000, 2000), (10_000, 8000))
QUOTA_MINUTES = tuple(
    (
        Fraction(requests, REQUESTS_PER_MINUTE),
        Fraction(requests * INPUT_TOKENS_PER_REQUEST, INPUT_TOKENS_PER_MINUTE),
        Fraction(requests * output_per_request, OUTPUT_TOKENS_PER_MINUTE),
    )
    for requests, output_per_request in COLLECTION_CASES
)
PLANNING_MINUTES = tuple(max(limits) for limits in QUOTA_MINUTES)
PLANNING_HOURS = tuple(minutes / 60 for minutes in PLANNING_MINUTES)
PLANNING_DAYS = tuple(hours / 24 for hours in PLANNING_HOURS)
PROPOSED_OUTPUT_CEILING = 250_000
OUTPUT_QUOTA_SECONDS = Fraction(PROPOSED_OUTPUT_CEILING * 60, OUTPUT_TOKENS_PER_MINUTE)

if __name__ == "__main__":
    assert (SAVED_EXAMPLES, *EXAMPLE_VISITS) == (20, 60, 200)
    assert COLLECTION_REQUESTS == SAVED_EXAMPLES
    assert (ADDITIONAL_GENERATION_REQUESTS, ADDITIONAL_REPLAY_CALLS) == (0, 0)
    assert all(FIXED_EXAMPLE_VISITS % batch == 0 for batch in COMPARISON_BATCH_SIZES)
    assert BATCH_ROWS == ((10, 6, 30), (20, 3, 60))
    assert QUOTA_MINUTES[0] == (Fraction(50), Fraction(10), Fraction(400, 3))
    assert tuple(f"{hours:.2f}" for hours in PLANNING_HOURS) == ("2.22", "8.89", "22.22", "88.89")
    assert Fraction(100, 27) == PLANNING_DAYS[-1]
    assert Fraction(1000) == OUTPUT_QUOTA_SECONDS
    print(f"saved examples = {SAVED_EXAMPLES}")
    print(f"collection requests = {COLLECTION_REQUESTS}")
    for epochs, visits in zip(EPOCHS, EXAMPLE_VISITS, strict=True):
        print(f"{epochs} epochs = {visits} example visits")
    print(f"effective batch size = {EFFECTIVE_BATCH_SIZE}")
    print("Effective batch size | Updates for 60 visits | Visits in 3 updates")
    for row in BATCH_ROWS:
        print(" | ".join(str(value) for value in row))
    print("Responses | Mean output tokens | Planning hours | Planning days")
    for (requests, mean_output), hours, days in zip(
        COLLECTION_CASES, PLANNING_HOURS, PLANNING_DAYS, strict=True
    ):
        print(f"{requests} | {mean_output} | {hours:.2f} | {days:.2f}")
    print(f"250000 output tokens use {OUTPUT_QUOTA_SECONDS:.0f} seconds of base-rate output quota")
