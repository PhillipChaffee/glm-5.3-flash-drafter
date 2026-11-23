import math

import pytest

from glm_flash_drafter.features import CANONICAL_ARMS
from glm_flash_drafter.regeneration import GLM_STOP_TOKEN_IDS
from glm_flash_drafter.serving_eval import (
    AcceptanceBreakdown,
    BenchmarkPlan,
    CycleAcceptanceRecord,
    RollbackQualificationCase,
    build_gate4a_qualification_matrix,
    build_stage4_benchmark_plan,
    summarize_decoding_acceptance,
)


def test_acceptance_breakdown_gate4a_matrix_and_benchmark_plan() -> None:
    out = summarize_decoding_acceptance(
        [
            CycleAcceptanceRecord(8, 2, stopped_on_accepted_token=False),
            CycleAcceptanceRecord(8, 0, stopped_on_accepted_token=False),
            CycleAcceptanceRecord(8, 2, stopped_on_accepted_token=True),
        ],
        8,
    )
    assert math.isclose(out.mean_accepted_draft, 4.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(out.mean_committed_progress, 6.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(out.marginal_survival_by_pos[1], 2.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(out.conditional_accept_by_pos[1], 1.0, rel_tol=1e-9)

    cases = build_gate4a_qualification_matrix()
    assert {c.accepted_draft_tokens for c in cases} == set(range(9))
    assert {c.prefix_mod_4 for c in cases} == {0, 1, 2, 3}
    assert {c.stop_token_id for c in cases if c.stop_token_id is not None} == {
        154820,
        154827,
        154829,
    }
    assert any(c.context_len >= 32_768 for c in cases)
    assert any(c.temperature == 1.0 and c.top_p == 0.95 for c in cases)

    assert (
        build_stage4_benchmark_plan(
            (CANONICAL_ARMS["A"], CANONICAL_ARMS["G"])
        ).requires_custom_separate_stream_hook
        is False
    )
    assert (
        build_stage4_benchmark_plan(
            (CANONICAL_ARMS["D"], CANONICAL_ARMS["G"])
        ).requires_custom_separate_stream_hook
        is True
    )


def test_summarize_decoding_acceptance_positions_and_short_proposals() -> None:
    records = [
        CycleAcceptanceRecord(
            proposed_draft_tokens=2,
            accepted_draft_tokens=2,
            stopped_on_accepted_token=False,
        ),
        CycleAcceptanceRecord(
            proposed_draft_tokens=4,
            accepted_draft_tokens=1,
            stopped_on_accepted_token=True,
        ),
    ]
    out = summarize_decoding_acceptance(records, block_size=4)
    assert isinstance(out, AcceptanceBreakdown)
    assert out.num_cycles == 2
    assert math.isclose(out.mean_accepted_draft, 1.5, rel_tol=1e-9)
    assert math.isclose(out.mean_committed_progress, 2.0, rel_tol=1e-9)
    # pos 0: both proposed (>0), both accepted (>0) -> marginal 1.0, conditional 1.0
    assert math.isclose(out.marginal_survival_by_pos[0], 1.0, rel_tol=1e-9)
    assert math.isclose(out.conditional_accept_by_pos[0], 1.0, rel_tol=1e-9)
    # pos 1: both proposed (>1), 1 accepted (>1) -> marginal 0.5, conditional 0.5
    assert math.isclose(out.marginal_survival_by_pos[1], 0.5, rel_tol=1e-9)
    assert math.isclose(out.conditional_accept_by_pos[1], 0.5, rel_tol=1e-9)
    # pos 2: record 1 proposed (>2), accepted=1 -> marginal 0.0, reached=0 -> conditional 0.0
    assert math.isclose(out.marginal_survival_by_pos[2], 0.0, rel_tol=1e-9)
    assert math.isclose(out.conditional_accept_by_pos[2], 0.0, rel_tol=1e-9)
    # pos 3: record 1 proposed (>3), accepted=1 -> marginal 0.0, conditional 0.0
    assert math.isclose(out.marginal_survival_by_pos[3], 0.0, rel_tol=1e-9)
    assert math.isclose(out.conditional_accept_by_pos[3], 0.0, rel_tol=1e-9)

    # Position beyond all proposed_draft_tokens yields 0.0 for both marginal and conditional.
    short_out = summarize_decoding_acceptance(
        [CycleAcceptanceRecord(1, 1, stopped_on_accepted_token=False)],
        block_size=3,
    )
    assert short_out.marginal_survival_by_pos == (1.0, 0.0, 0.0)
    assert short_out.conditional_accept_by_pos == (1.0, 0.0, 0.0)


def test_cycle_acceptance_record_and_summary_validation() -> None:
    with pytest.raises(ValueError, match="proposed_draft_tokens"):
        CycleAcceptanceRecord(0, 0, stopped_on_accepted_token=False)
    with pytest.raises(ValueError, match="accepted_draft_tokens"):
        CycleAcceptanceRecord(8, -1, stopped_on_accepted_token=False)
    with pytest.raises(ValueError, match="accepted_draft_tokens"):
        CycleAcceptanceRecord(8, 9, stopped_on_accepted_token=False)
    with pytest.raises(ValueError, match="stopped_on_accepted_token"):
        CycleAcceptanceRecord(8, 0, stopped_on_accepted_token=True)

    with pytest.raises(ValueError, match="block_size"):
        summarize_decoding_acceptance(
            [CycleAcceptanceRecord(8, 1, stopped_on_accepted_token=False)],
            block_size=0,
        )
    with pytest.raises(ValueError, match="records"):
        summarize_decoding_acceptance([], block_size=8)


def test_gate4a_qualification_matrix_coverage_and_validation() -> None:
    cases = build_gate4a_qualification_matrix()
    assert len({c.case_id for c in cases}) == len(cases)
    assert all(c.verify_rows == 9 for c in cases)
    assert all(c.context_len > 2048 for c in cases)
    assert all(c.context_len % 4 == c.prefix_mod_4 for c in cases)
    assert any(c.temperature == 0.0 for c in cases)
    assert any(c.temperature == 1.0 and c.top_p == 0.95 for c in cases)

    stop_pairs = {(c.stop_token_id, c.dsa_pool_slot) for c in cases if c.stop_token_id is not None}
    expected_stop_pairs = {(stop_id, slot) for stop_id in GLM_STOP_TOKEN_IDS for slot in range(4)}
    assert stop_pairs == expected_stop_pairs

    with pytest.raises(ValueError, match="case_id"):
        RollbackQualificationCase("", 9, 0, 0, 2560, None, 0, 0.0, 1.0)
    with pytest.raises(ValueError, match="verify_rows"):
        RollbackQualificationCase("c", 0, 0, 0, 2560, None, 0, 0.0, 1.0)
    with pytest.raises(ValueError, match="accepted_draft_tokens"):
        RollbackQualificationCase("c", 9, 9, 0, 2560, None, 0, 0.0, 1.0)
    with pytest.raises(ValueError, match="prefix_mod_4"):
        RollbackQualificationCase("c", 9, 0, 4, 2560, None, 0, 0.0, 1.0)
    with pytest.raises(ValueError, match="context_len"):
        RollbackQualificationCase("c", 9, 0, 0, 0, None, 0, 0.0, 1.0)
    with pytest.raises(ValueError, match="stop_token_id"):
        RollbackQualificationCase("c", 9, 1, 0, 2560, 999, 0, 0.0, 1.0)
    with pytest.raises(ValueError, match="dsa_pool_slot"):
        RollbackQualificationCase("c", 9, 0, 0, 2560, None, 4, 0.0, 1.0)
    with pytest.raises(ValueError, match="temperature"):
        RollbackQualificationCase("c", 9, 0, 0, 2560, None, 0, -0.1, 1.0)
    with pytest.raises(ValueError, match="top_p"):
        RollbackQualificationCase("c", 9, 0, 0, 2560, None, 0, 1.0, 0.0)


def test_stage4_benchmark_plan_fields_and_validation() -> None:
    plan = build_stage4_benchmark_plan((CANONICAL_ARMS["A"], CANONICAL_ARMS["G"]))
    assert isinstance(plan, BenchmarkPlan)
    assert plan.finalists == (CANONICAL_ARMS["A"], CANONICAL_ARMS["G"])
    assert plan.requires_custom_separate_stream_hook is False
    assert plan.buckets == ("code", "chat", "long_context_4k_48k")
    assert plan.min_prompts_per_bucket == 100
    assert plan.interleaved_rounds == 5
    assert plan.concurrencies == (1, 4, 16, 32)
    assert plan.capture_attribution_steps == (
        "target_only",
        "target_plus_capture_hook",
        "target_plus_feature_projection_transport",
        "full_speculative_decode",
    )
    assert plan.use_forced_acceptance is False

    with pytest.raises(ValueError, match="finalists"):
        build_stage4_benchmark_plan(())
