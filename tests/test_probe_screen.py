import math
from collections.abc import Sequence

import pytest

from glm_flash_drafter.features import (
    HIDDEN_SIZE,
    VOCAB_SIZE,
    FeatureSet,
    FeatureSlot,
    StreamMode,
)
from glm_flash_drafter.probe_screen import (
    CandidateEval,
    GreedySelectionPolicy,
    GreedySelectionResult,
    ProbeConfig,
    align_anchor_probe_positions,
    compute_elsi_diagnostic,
    estimate_probe_params,
    is_redundant_slot_addition,
    run_greedy_feature_selection,
)


def test_probe_alignment_width_unit_budget_and_batch_greedy_selection() -> None:
    assert align_anchor_probe_positions(10, 30, 8) == (9, 10, (10, 11, 12, 13, 14, 15, 16, 17))
    stream_modes: tuple[StreamMode, ...] = ("stream_0", "stream_1", "stream_2", "stream_3")
    all_four = [FeatureSlot(44, mode) for mode in stream_modes]
    assert is_redundant_slot_addition(all_four, FeatureSlot(44, "raw_mean")) is True
    assert is_redundant_slot_addition(all_four[:3], FeatureSlot(44, "raw_mean")) is False
    assert estimate_probe_params(4096, 256, 8) == 10_485_760
    assert estimate_probe_params(16_384, 256, 8) == 13_631_488
    c_concat = FeatureSlot(44, "concat4")
    c_s0 = FeatureSlot(29, "stream_0")
    c_extra = FeatureSlot(43, "raw_mean")

    def batch_scorer(subsets: Sequence[tuple[FeatureSlot, ...]]) -> list[CandidateEval]:
        out: list[CandidateEval] = []
        for slots in subsets:
            ids = {s.slot_id for s in slots}
            val = 2.0 + (0.40 if "B45.concat4" in ids else 0.0) + (0.12 if "B30.S0" in ids else 0.0)
            out.append(CandidateEval(s_tau=val, family_scores={f"f{i}": val for i in range(20)}))
        return out

    res = run_greedy_feature_selection(
        [c_concat, c_s0, c_extra],
        batch_scorer,
        GreedySelectionPolicy(5, 3, 0.02, enable_one_for_one_swap=False),
    )
    assert [s.slot_id for s in res.selected_slots] == ["B45.concat4", "B30.S0"]
    assert res.total_width_units == 5
    assert isinstance(res, GreedySelectionResult)
    feature_set = res.to_feature_set()
    assert feature_set == FeatureSet(name="C", slots=(c_concat, c_s0))


def test_probe_config_and_policy_defaults_and_validation() -> None:
    cfg = ProbeConfig()
    assert cfg.bottleneck_rank == 256
    assert cfg.horizons == 8
    assert cfg.chunk_size_anchors == 64
    assert cfg.seeds == (42, 43, 44)
    assert cfg.coarse_top_k is None
    assert cfg.vocab_size == VOCAB_SIZE

    with pytest.raises(ValueError, match="bottleneck_rank"):
        ProbeConfig(bottleneck_rank=0)
    with pytest.raises(ValueError, match="horizons"):
        ProbeConfig(horizons=0)
    with pytest.raises(ValueError, match="chunk_size_anchors"):
        ProbeConfig(chunk_size_anchors=0)
    with pytest.raises(ValueError, match="seeds"):
        ProbeConfig(seeds=())
    with pytest.raises(ValueError, match="coarse_top_k"):
        ProbeConfig(coarse_top_k=0)
    with pytest.raises(ValueError, match="vocab_size"):
        ProbeConfig(vocab_size=0)

    policy = GreedySelectionPolicy()
    assert policy.max_width_units == 5
    assert policy.min_width_units == 3
    assert math.isclose(policy.min_lcb_gain, 0.01)
    assert policy.enable_one_for_one_swap is True

    with pytest.raises(ValueError, match="max_width_units"):
        GreedySelectionPolicy(max_width_units=0)
    with pytest.raises(ValueError, match="min_width_units"):
        GreedySelectionPolicy(max_width_units=5, min_width_units=0)
    with pytest.raises(ValueError, match="min_width_units"):
        GreedySelectionPolicy(max_width_units=3, min_width_units=4)
    with pytest.raises(ValueError, match="min_lcb_gain"):
        GreedySelectionPolicy(min_lcb_gain=-0.01)
    with pytest.raises(ValueError, match="bootstrap_resamples"):
        GreedySelectionPolicy(bootstrap_resamples=0)
    with pytest.raises(ValueError, match="bootstrap_alpha"):
        GreedySelectionPolicy(bootstrap_alpha=0.0)
    with pytest.raises(ValueError, match="bootstrap_alpha"):
        GreedySelectionPolicy(bootstrap_alpha=1.0)

    with pytest.raises(ValueError, match="family_scores"):
        CandidateEval(s_tau=2.0, family_scores={})


def test_estimate_probe_params_and_alignment_validation() -> None:
    assert estimate_probe_params(HIDDEN_SIZE) == 10_485_760
    with pytest.raises(ValueError, match="feature_dim"):
        estimate_probe_params(0)
    with pytest.raises(ValueError, match="bottleneck_rank"):
        estimate_probe_params(4096, bottleneck_rank=0)
    with pytest.raises(ValueError, match="horizons"):
        estimate_probe_params(4096, horizons=0)

    assert align_anchor_probe_positions(1, 9, 8) == (0, 1, (1, 2, 3, 4, 5, 6, 7, 8))
    with pytest.raises(ValueError, match="horizons"):
        align_anchor_probe_positions(5, 20, 0)
    with pytest.raises(ValueError, match="seq_len"):
        align_anchor_probe_positions(5, 0, 8)
    with pytest.raises(ValueError, match="anchor_pos"):
        align_anchor_probe_positions(0, 20, 8)
    with pytest.raises(ValueError, match="seq_len"):
        align_anchor_probe_positions(13, 20, 8)


def test_is_redundant_slot_addition_all_modes() -> None:
    s0 = FeatureSlot(44, "stream_0")
    s1 = FeatureSlot(44, "stream_1")
    s2 = FeatureSlot(44, "stream_2")
    s3 = FeatureSlot(44, "stream_3")
    concat4 = FeatureSlot(44, "concat4")
    raw_mean = FeatureSlot(44, "raw_mean")
    other_decoder_s0 = FeatureSlot(43, "stream_0")

    assert is_redundant_slot_addition([s0], s0) is True
    assert is_redundant_slot_addition([concat4], raw_mean) is True
    assert is_redundant_slot_addition([concat4], s0) is True
    assert is_redundant_slot_addition([s0], concat4) is True
    assert is_redundant_slot_addition([raw_mean], concat4) is True
    assert is_redundant_slot_addition([raw_mean, s0, s1, s2], s3) is True
    assert is_redundant_slot_addition([other_decoder_s0], concat4) is False
    assert is_redundant_slot_addition([raw_mean], s0) is False
    assert is_redundant_slot_addition([raw_mean, s0, s1], s2) is False


def test_greedy_selection_batches_per_round_respects_min_width_and_early_stops() -> None:
    slots = [
        FeatureSlot(44, "raw_mean"),
        FeatureSlot(43, "raw_mean"),
        FeatureSlot(42, "raw_mean"),
        FeatureSlot(41, "raw_mean"),
    ]
    batch_sizes: list[int] = []

    def batch_scorer(subsets: Sequence[tuple[FeatureSlot, ...]]) -> list[CandidateEval]:
        batch_sizes.append(len(subsets))
        evals: list[CandidateEval] = []
        for subset in subsets:
            ids = {s.slot_id for s in subset}
            score = 2.0
            if "M45" in ids:
                score += 0.30
            if "M44" in ids:
                score += 0.002
            if "M43" in ids:
                score += 0.001
            evals.append(
                CandidateEval(s_tau=score, family_scores={f"f{i}": score for i in range(10)})
            )
        return evals

    # min_width_units=2 forces Round 2 even though gain (0.002) < min_lcb_gain (0.05),
    # then Round 3 stops because width (2) >= min_width_units and gain (0.001) < 0.05.
    res = run_greedy_feature_selection(
        [*slots, slots[0]],
        batch_scorer,
        GreedySelectionPolicy(
            max_width_units=4,
            min_width_units=2,
            min_lcb_gain=0.05,
            enable_one_for_one_swap=False,
        ),
    )
    assert batch_sizes == [4, 3, 2]
    assert [s.slot_id for s in res.selected_slots] == ["M45", "M44"]
    assert res.total_width_units == 2
    assert res.rounds_completed == 2
    assert res.swap_applied is False
    assert len(res.lcb_gains_by_round) == 1


def test_greedy_selection_one_for_one_swap_pass() -> None:
    s_a = FeatureSlot(44, "raw_mean")
    s_b = FeatureSlot(43, "raw_mean")
    s_c = FeatureSlot(42, "raw_mean")
    s_d = FeatureSlot(41, "raw_mean")

    # Round 1 picks s_a (2.20). Round 2 picks s_b (2.30).
    # Swap pass discovers replacing s_a with s_c + keeping s_b yields 2.60!
    def batch_scorer(subsets: Sequence[tuple[FeatureSlot, ...]]) -> list[CandidateEval]:
        evals: list[CandidateEval] = []
        for subset in subsets:
            ids = frozenset(s.slot_id for s in subset)
            score_map = {
                frozenset({"M45"}): 2.20,
                frozenset({"M44"}): 2.10,
                frozenset({"M43"}): 2.05,
                frozenset({"M42"}): 2.00,
                frozenset({"M45", "M44"}): 2.30,
                frozenset({"M45", "M43"}): 2.21,
                frozenset({"M45", "M42"}): 2.20,
                frozenset({"M43", "M44"}): 2.60,
                frozenset({"M42", "M44"}): 2.25,
            }
            val = score_map.get(ids, 2.0)
            evals.append(CandidateEval(s_tau=val, family_scores={f"f{i}": val for i in range(10)}))
        return evals

    res = run_greedy_feature_selection(
        [s_a, s_b, s_c, s_d, FeatureSlot(40, "concat4")],
        batch_scorer,
        GreedySelectionPolicy(
            max_width_units=2,
            min_width_units=2,
            min_lcb_gain=0.05,
            enable_one_for_one_swap=True,
        ),
    )
    assert res.swap_applied is True
    assert {s.slot_id for s in res.selected_slots} == {"M43", "M44"}
    assert math.isclose(res.best_eval.s_tau, 2.60)

    # When swap gain is below threshold, no swap is applied.
    res_no_swap = run_greedy_feature_selection(
        [s_a, s_b, s_c, s_d],
        batch_scorer,
        GreedySelectionPolicy(
            max_width_units=2,
            min_width_units=2,
            min_lcb_gain=0.50,
            enable_one_for_one_swap=True,
        ),
    )
    assert res_no_swap.swap_applied is False
    assert [s.slot_id for s in res_no_swap.selected_slots] == ["M45", "M44"]


def test_greedy_selection_edge_cases_and_validation() -> None:
    s0 = FeatureSlot(44, "raw_mean")
    concat4 = FeatureSlot(44, "concat4")

    def const_scorer(subsets: Sequence[tuple[FeatureSlot, ...]]) -> list[CandidateEval]:
        return [CandidateEval(s_tau=2.0, family_scores={"f0": 2.0}) for _ in subsets]

    with pytest.raises(ValueError, match="candidates"):
        run_greedy_feature_selection([], const_scorer)

    with pytest.raises(ValueError, match="max_width_units"):
        run_greedy_feature_selection(
            [concat4],
            const_scorer,
            GreedySelectionPolicy(max_width_units=3, min_width_units=1),
        )

    def bad_len_scorer(subsets: Sequence[tuple[FeatureSlot, ...]]) -> list[CandidateEval]:
        return []

    with pytest.raises(ValueError, match="batch_scorer"):
        run_greedy_feature_selection([s0], bad_len_scorer)

    # Single candidate exhausts feasible extensions before max_width_units and has no swap options.
    res = run_greedy_feature_selection(
        [s0],
        const_scorer,
        GreedySelectionPolicy(max_width_units=3, min_width_units=1, enable_one_for_one_swap=True),
    )
    assert res.selected_slots == (s0,)
    assert res.swap_applied is False

    # Mismatched family keys between rounds raise ValueError.
    call_count = 0

    def mismatched_family_scorer(
        subsets: Sequence[tuple[FeatureSlot, ...]],
    ) -> list[CandidateEval]:
        nonlocal call_count
        call_count += 1
        key = "fam_a" if call_count == 1 else "fam_b"
        return [CandidateEval(s_tau=2.0, family_scores={key: 2.0}) for _ in subsets]

    with pytest.raises(ValueError, match="family_scores"):
        run_greedy_feature_selection(
            [s0, FeatureSlot(43, "raw_mean")],
            mismatched_family_scorer,
            GreedySelectionPolicy(max_width_units=2, min_width_units=2),
        )


def test_compute_elsi_diagnostic() -> None:
    s_tau_curve = {44: 3.0, 2: 2.0, 17: 2.4, 35: 2.8}
    elsi = compute_elsi_diagnostic(s_tau_curve)
    assert list(elsi.keys()) == [2, 17, 35, 44]
    assert math.isclose(elsi[2], 0.0, abs_tol=1e-12)
    assert math.isclose(elsi[17], 0.4, rel_tol=1e-9)
    assert math.isclose(elsi[35], 0.8, rel_tol=1e-9)
    assert math.isclose(elsi[44], 1.0, rel_tol=1e-9)

    tvd_curve = {2: 0.50, 17: 0.30, 44: 0.10}
    elsi_tvd = compute_elsi_diagnostic(tvd_curve, higher_is_better=False)
    assert math.isclose(elsi_tvd[2], 0.0, abs_tol=1e-12)
    assert math.isclose(elsi_tvd[17], 0.5, rel_tol=1e-9)
    assert math.isclose(elsi_tvd[44], 1.0, rel_tol=1e-9)

    declining = compute_elsi_diagnostic({2: 3.0, 17: 2.5, 44: 2.0})
    assert math.isclose(declining[2], 1.0, rel_tol=1e-9)
    assert math.isclose(declining[17], 0.5, rel_tol=1e-9)
    assert math.isclose(declining[44], 0.0, abs_tol=1e-12)

    non_monotonic = compute_elsi_diagnostic({2: 2.5, 17: 2.0, 44: 3.0})
    assert math.isclose(non_monotonic[2], 0.5, rel_tol=1e-9)
    assert math.isclose(non_monotonic[17], 0.0, abs_tol=1e-12)
    assert math.isclose(non_monotonic[44], 1.0, rel_tol=1e-9)

    flat = compute_elsi_diagnostic({2: 2.5, 44: 2.5})
    assert flat == {2: 1.0, 44: 1.0}

    with pytest.raises(ValueError, match="non-empty"):
        compute_elsi_diagnostic({})
