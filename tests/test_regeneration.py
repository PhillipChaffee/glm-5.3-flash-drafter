from pathlib import Path

import pytest

from glm_flash_drafter.regeneration import (
    GLM_STOP_TOKEN_IDS,
    GenerationRecipe,
    RegenerationJournal,
    TurnAttemptRecord,
    assign_prompt_family_splits,
    build_current_turn_loss_mask,
    strip_padding_by_length,
)


def test_strip_padding_by_length_preserves_real_eos_and_stop_tokens() -> None:
    eos = 154820
    assert strip_padding_by_length((42, 99, eos, eos, eos), unpadded_length=3) == (42, 99, eos)
    assert frozenset({154820, 154827, 154829}) == GLM_STOP_TOKEN_IDS
    assert build_current_turn_loss_mask(3, 2) == (0, 0, 0, 1, 1)


def test_strip_padding_and_loss_mask_edge_cases_and_validation() -> None:
    assert strip_padding_by_length((1, 2, 3), unpadded_length=0) == ()
    assert strip_padding_by_length((1, 2, 3), unpadded_length=3) == (1, 2, 3)
    with pytest.raises(ValueError, match="unpadded_length"):
        strip_padding_by_length((1, 2), unpadded_length=-1)
    with pytest.raises(ValueError, match="unpadded_length"):
        strip_padding_by_length((1, 2), unpadded_length=3)

    assert build_current_turn_loss_mask(0, 0) == ()
    with pytest.raises(ValueError, match="prompt_len"):
        build_current_turn_loss_mask(-1, 2)
    with pytest.raises(ValueError, match="completion_len"):
        build_current_turn_loss_mask(2, -1)


def test_generation_recipe_defaults_and_validation() -> None:
    recipe = GenerationRecipe(dataset_revision="af60f3c")
    assert recipe.temperature == 1.0
    assert recipe.top_p == 0.95
    assert recipe.reasoning_effort == "max"
    assert recipe.clear_thinking is False
    assert recipe.max_input_tokens == 65_536
    assert recipe.max_output_tokens == 32_768
    assert recipe.max_attempts == 50
    assert recipe.max_retries_per_turn == 2
    assert recipe.max_accounted_output_tokens == 500_000

    with pytest.raises(ValueError, match="dataset_revision"):
        GenerationRecipe(dataset_revision="")
    with pytest.raises(ValueError, match="temperature"):
        GenerationRecipe(dataset_revision="af60f3c", temperature=-0.1)
    with pytest.raises(ValueError, match="top_p"):
        GenerationRecipe(dataset_revision="af60f3c", top_p=0.0)
    with pytest.raises(ValueError, match="top_p"):
        GenerationRecipe(dataset_revision="af60f3c", top_p=1.1)
    with pytest.raises(ValueError, match="max_input_tokens"):
        GenerationRecipe(dataset_revision="af60f3c", max_input_tokens=0)
    with pytest.raises(ValueError, match="max_output_tokens"):
        GenerationRecipe(dataset_revision="af60f3c", max_output_tokens=0)
    with pytest.raises(ValueError, match="max_attempts"):
        GenerationRecipe(dataset_revision="af60f3c", max_attempts=0)
    with pytest.raises(ValueError, match="max_retries_per_turn"):
        GenerationRecipe(dataset_revision="af60f3c", max_retries_per_turn=-1)
    with pytest.raises(ValueError, match="max_accounted_output_tokens"):
        GenerationRecipe(dataset_revision="af60f3c", max_accounted_output_tokens=0)


def test_journal_rejects_missing_engine_ids_enforces_single_accept_and_splits(
    tmp_path: Path,
) -> None:
    recipe = GenerationRecipe(
        dataset_revision="af60f3c",
        max_attempts=5,
        max_accounted_output_tokens=100,
    )
    path = tmp_path / "journal.jsonl"
    j1 = RegenerationJournal(path, recipe)
    assert j1.reserve_attempt("c1:t0") == 0
    with pytest.raises(ValueError, match="exact engine prompt"):
        j1.commit_attempt(TurnAttemptRecord("c1:t0", 0, (), (5, 6), 0, 2, "stop", 154820, 2))
    j1.commit_attempt(
        TurnAttemptRecord("c1:t0", 0, (1, 2), (3, 4, 154820), 2, 3, "stop", 154820, 3)
    )
    j2 = RegenerationJournal(path, recipe)
    assert "c1:t0" in j2.accepted_turn_ids()
    assert j2.remaining_output_budget() == 97
    with pytest.raises(ValueError, match="already accepted"):
        j2.reserve_attempt("c1:t0")
    splits = assign_prompt_family_splits([f"fam_{i}" for i in range(100)], seed=42)
    assert {k: sum(1 for v in splits.values() if v == k) for k in ("train", "val", "test")} == {
        "train": 80,
        "val": 10,
        "test": 10,
    }


def test_journal_retries_limits_budget_and_validation(tmp_path: Path) -> None:
    recipe = GenerationRecipe(
        dataset_revision="af60f3c",
        max_attempts=3,
        max_retries_per_turn=1,
        max_accounted_output_tokens=10,
    )
    path = tmp_path / "nested" / "journal.jsonl"
    journal = RegenerationJournal(path, recipe)

    with pytest.raises(ValueError, match="turn_id"):
        journal.reserve_attempt("")

    assert journal.reserve_attempt("c1:t0") == 0
    with pytest.raises(ValueError, match="exact engine completion"):
        journal.commit_attempt(TurnAttemptRecord("c1:t0", 0, (1, 2), (), 2, 0, "stop", 154820, 0))
    with pytest.raises(ValueError, match="exact engine prompt"):
        journal.commit_attempt(TurnAttemptRecord("c1:t0", 0, (1,), (3, 4), 2, 2, "stop", 154820, 2))
    with pytest.raises(ValueError, match="exact engine completion"):
        journal.commit_attempt(TurnAttemptRecord("c1:t0", 0, (1, 2), (3,), 2, 2, "stop", 154820, 2))
    with pytest.raises(ValueError, match="accounted_output_tokens"):
        journal.commit_attempt(
            TurnAttemptRecord("c1:t0", 0, (1, 2), (3, 4), 2, 2, "length", None, -1)
        )

    # First attempt ends by length (not accepted), so a retry is allowed.
    journal.commit_attempt(TurnAttemptRecord("c1:t0", 0, (1, 2), (3, 4), 2, 2, "length", None, 4))
    assert "c1:t0" not in journal.accepted_turn_ids()
    assert journal.remaining_output_budget() == 6

    assert journal.reserve_attempt("c1:t0") == 1
    journal.commit_attempt(TurnAttemptRecord("c1:t0", 1, (1, 2), (3, 4), 2, 2, "length", None, 2))
    assert journal.remaining_output_budget() == 4

    # Per-turn retry budget (1 initial + 1 retry = 2 attempts) is now exhausted.
    with pytest.raises(ValueError, match="retry limit"):
        journal.reserve_attempt("c1:t0")

    # Different turn uses the 3rd (and final) total attempt and exhausts output budget.
    assert journal.reserve_attempt("c2:t0") == 0
    journal.commit_attempt(
        TurnAttemptRecord("c2:t0", 0, (7,), (8, 154820), 1, 2, "stop", 154820, 4)
    )
    assert journal.remaining_output_budget() == 0

    # Committing again to an already accepted turn is rejected.
    with pytest.raises(ValueError, match="already accepted"):
        journal.commit_attempt(
            TurnAttemptRecord("c2:t0", 1, (7,), (8, 154820), 1, 2, "stop", 154820, 1)
        )

    # Max attempts reached.
    with pytest.raises(ValueError, match="max_attempts"):
        journal.reserve_attempt("c3:t0")


def test_journal_output_budget_exhaustion_and_blank_lines(tmp_path: Path) -> None:
    recipe = GenerationRecipe(
        dataset_revision="af60f3c",
        max_attempts=5,
        max_retries_per_turn=2,
        max_accounted_output_tokens=5,
    )
    path = tmp_path / "journal.jsonl"
    j1 = RegenerationJournal(path, recipe)
    assert j1.reserve_attempt("c1:t0") == 0
    j1.commit_attempt(TurnAttemptRecord("c1:t0", 0, (1,), (2, 154820), 1, 2, "stop", 154820, 5))

    # Append a blank line to verify reload skips empty lines gracefully.
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n")

    j2 = RegenerationJournal(path, recipe)
    assert j2.accepted_turn_ids() == frozenset({"c1:t0"})
    assert j2.remaining_output_budget() == 0
    with pytest.raises(ValueError, match="output budget"):
        j2.reserve_attempt("c2:t0")


def test_prompt_family_splits_deterministic_and_leak_free() -> None:
    families = [f"fam_{i}" for i in range(100)]
    split_a = assign_prompt_family_splits(families, seed=42)
    split_b = assign_prompt_family_splits(list(reversed(families)) + families[:10], seed=42)
    assert split_a == split_b
    assert len(split_a) == 100

    split_other_seed = assign_prompt_family_splits(families, seed=99)
    assert split_other_seed != split_a
    assert assign_prompt_family_splits([], seed=42) == {}


def test_journal_direct_commit_and_malformed_record_error(tmp_path: Path) -> None:
    recipe = GenerationRecipe(dataset_revision="af60f3c", max_attempts=5)
    path = tmp_path / "direct.jsonl"
    journal = RegenerationJournal(path, recipe)
    journal.commit_attempt(
        TurnAttemptRecord("c9:t0", 0, (10,), (11, 154820), 1, 2, "stop", 154820, 2)
    )
    assert "c9:t0" in journal.accepted_turn_ids()

    with pytest.raises(TypeError, match="must be lists"):
        TurnAttemptRecord.from_dict(
            {
                "turn_id": "c9:t0",
                "attempt_index": 0,
                "prompt_token_ids": "not-a-list",
                "completion_token_ids": [1, 2],
                "prompt_len": 1,
                "completion_len": 2,
                "finish_reason": "stop",
                "stop_token_id": 154820,
                "accounted_output_tokens": 2,
            }
        )
