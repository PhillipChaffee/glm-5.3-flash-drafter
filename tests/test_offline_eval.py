import math

import pytest

from glm_flash_drafter.offline_eval import (
    AnchorEvalRecord,
    ArmRankingRow,
    OfflineArmReport,
    rank_stage3_arms,
    summarize_offline_arm,
)


def test_offline_evaluator_stratifies_length_and_ranks_vs_control() -> None:
    recs = [
        AnchorEvalRecord("f1", "code", 512, full_eight_eligible=True, overlaps=(0.9,) * 8),
        AnchorEvalRecord("f2", "code", 4096, full_eight_eligible=True, overlaps=(0.8,) * 8),
        AnchorEvalRecord("f3", "chat", 300, full_eight_eligible=False, overlaps=(0.5, 0.5)),
    ]
    report = summarize_offline_arm("G", recs)
    assert isinstance(report, OfflineArmReport)
    assert report.censored_block_count == 1
    assert report.eligible_anchor_count == 2
    assert set(report.by_length_bin_s_tau) == {"<=2048", ">2048"}
    assert math.isclose(report.survival_by_pos[0], 0.85, rel_tol=1e-9)

    h_rep = summarize_offline_arm(
        "H",
        [
            AnchorEvalRecord(f"f{i}", "code", 1000, full_eight_eligible=True, overlaps=(0.7,) * 8)
            for i in range(12)
        ],
    )
    g_rep = summarize_offline_arm(
        "G",
        [
            AnchorEvalRecord(f"f{i}", "code", 1000, full_eight_eligible=True, overlaps=(0.8,) * 8)
            for i in range(12)
        ],
    )
    ranked = rank_stage3_arms([h_rep, g_rep])
    assert ranked[0].arm_name == "G"
    assert ranked[0].delta_vs_control_lcb > 0.0


def test_summarize_offline_arm_domains_families_and_custom_threshold() -> None:
    recs = [
        AnchorEvalRecord("f1", "code", 1024, full_eight_eligible=True, overlaps=(0.9, 0.8)),
        AnchorEvalRecord("f1", "code", 1025, full_eight_eligible=True, overlaps=(0.7, 0.6)),
        AnchorEvalRecord("f2", "math", 512, full_eight_eligible=True, overlaps=(0.5, 0.5)),
        AnchorEvalRecord("f3", "chat", 9000, full_eight_eligible=False, overlaps=(0.1,)),
    ]
    report = summarize_offline_arm("A", recs, long_context_threshold=1024)
    assert report.arm_name == "A"
    assert report.eligible_anchor_count == 3
    assert report.censored_block_count == 1
    assert set(report.by_domain_s_tau) == {"code", "math"}
    assert "chat" not in report.by_domain_s_tau
    assert set(report.by_length_bin_s_tau) == {"<=1024", ">1024"}
    assert set(report.family_s_tau) == {"f1", "f2"}
    assert "f3" not in report.family_s_tau

    # f1 has two anchors: (0.9, 0.8) -> 1 + 0.9 + 0.72 = 2.62; (0.7, 0.6) -> 1 + 0.7 + 0.42 = 2.12
    assert math.isclose(report.family_s_tau["f1"], (2.62 + 2.12) / 2.0, rel_tol=1e-9)
    # f2 has one anchor: (0.5, 0.5) -> 1 + 0.5 + 0.25 = 1.75
    assert math.isclose(report.family_s_tau["f2"], 1.75, rel_tol=1e-9)
    assert math.isclose(report.by_domain_s_tau["code"], (2.62 + 2.12) / 2.0, rel_tol=1e-9)
    assert math.isclose(report.by_domain_s_tau["math"], 1.75, rel_tol=1e-9)
    assert math.isclose(report.by_length_bin_s_tau["<=1024"], (2.62 + 1.75) / 2.0, rel_tol=1e-9)
    assert math.isclose(report.by_length_bin_s_tau[">1024"], 2.12, rel_tol=1e-9)
    assert math.isclose(report.mean_overlap_by_pos[0], (0.9 + 0.7 + 0.5) / 3.0, rel_tol=1e-9)
    assert math.isclose(report.mean_overlap_by_pos[1], (0.8 + 0.6 + 0.5) / 3.0, rel_tol=1e-9)


def test_summarize_offline_arm_validation() -> None:
    valid_rec = AnchorEvalRecord("f1", "code", 512, full_eight_eligible=True, overlaps=(0.8,) * 8)
    censored_rec = AnchorEvalRecord("f2", "code", 512, full_eight_eligible=False, overlaps=(0.5,))

    with pytest.raises(ValueError, match="arm_name"):
        summarize_offline_arm("", [valid_rec])
    with pytest.raises(ValueError, match="long_context_threshold"):
        summarize_offline_arm("G", [valid_rec], long_context_threshold=0)
    with pytest.raises(ValueError, match="full_eight_eligible"):
        summarize_offline_arm("G", [])
    with pytest.raises(ValueError, match="full_eight_eligible"):
        summarize_offline_arm("G", [censored_rec])


def test_rank_stage3_arms_control_deltas_tie_breaking_and_shared_families() -> None:
    ctrl_recs = [
        AnchorEvalRecord("f1", "code", 512, full_eight_eligible=True, overlaps=(0.6,) * 4),
        AnchorEvalRecord("f2", "code", 512, full_eight_eligible=True, overlaps=(0.6,) * 4),
        AnchorEvalRecord("f3", "code", 512, full_eight_eligible=True, overlaps=(0.6,) * 4),
    ]
    # Arms B and A have identical s_tau and identical deltas vs control -> tie-break by arm_name.
    tie_recs = [
        AnchorEvalRecord("f1", "code", 512, full_eight_eligible=True, overlaps=(0.8,) * 4),
        AnchorEvalRecord("f2", "code", 512, full_eight_eligible=True, overlaps=(0.8,) * 4),
        AnchorEvalRecord("f3", "code", 512, full_eight_eligible=True, overlaps=(0.8,) * 4),
    ]
    h_rep = summarize_offline_arm("H", ctrl_recs)
    b_rep = summarize_offline_arm("B", tie_recs)
    a_rep = summarize_offline_arm("A", tie_recs)

    ranked = rank_stage3_arms([h_rep, b_rep, a_rep], control_name="H", seed=123)
    assert [row.rank for row in ranked] == [1, 2, 3]
    assert [row.arm_name for row in ranked] == ["A", "B", "H"]
    assert all(isinstance(row, ArmRankingRow) for row in ranked)

    control_row = ranked[2]
    assert control_row.arm_name == "H"
    assert control_row.delta_vs_control_mean == 0.0
    assert control_row.delta_vs_control_lcb == 0.0
    assert control_row.delta_vs_control_ucb == 0.0
    assert control_row.survival_by_pos == h_rep.survival_by_pos

    assert math.isclose(ranked[0].delta_vs_control_mean, a_rep.s_tau - h_rep.s_tau, rel_tol=1e-9)
    assert ranked[0].delta_vs_control_lcb <= ranked[0].delta_vs_control_mean
    assert ranked[0].delta_vs_control_mean <= ranked[0].delta_vs_control_ucb

    ranked_reordered = rank_stage3_arms([a_rep, h_rep, b_rep], control_name="H", seed=123)
    assert ranked == ranked_reordered


def test_rank_stage3_arms_tie_breaks_by_lcb_before_name() -> None:
    # Two arms with equal s_tau on 2 families: Z has constant +0.25 delta (LCB = 0.25),
    # while A has variable deltas (0.0 and +0.50, LCB = 0.0).
    h_rep = summarize_offline_arm(
        "H",
        [
            AnchorEvalRecord("f1", "code", 512, full_eight_eligible=True, overlaps=(0.5,)),
            AnchorEvalRecord("f2", "code", 512, full_eight_eligible=True, overlaps=(0.5,)),
        ],
    )
    z_rep = summarize_offline_arm(
        "Z",
        [
            AnchorEvalRecord("f1", "code", 512, full_eight_eligible=True, overlaps=(0.75,)),
            AnchorEvalRecord("f2", "code", 512, full_eight_eligible=True, overlaps=(0.75,)),
        ],
    )
    a_rep = summarize_offline_arm(
        "A",
        [
            AnchorEvalRecord("f1", "code", 512, full_eight_eligible=True, overlaps=(0.5,)),
            AnchorEvalRecord("f2", "code", 512, full_eight_eligible=True, overlaps=(1.0,)),
        ],
    )
    assert math.isclose(z_rep.s_tau, a_rep.s_tau, rel_tol=1e-12)
    ranked = rank_stage3_arms([h_rep, a_rep, z_rep], control_name="H", seed=42)
    assert [row.arm_name for row in ranked] == ["Z", "A", "H"]
    assert ranked[0].delta_vs_control_lcb > ranked[1].delta_vs_control_lcb


def test_rank_stage3_arms_validation() -> None:
    h_rep = summarize_offline_arm(
        "H", [AnchorEvalRecord("f1", "code", 512, full_eight_eligible=True, overlaps=(0.7,) * 4)]
    )
    disjoint_rep = summarize_offline_arm(
        "D",
        [AnchorEvalRecord("f_other", "code", 512, full_eight_eligible=True, overlaps=(0.8,) * 4)],
    )

    with pytest.raises(ValueError, match="non-empty"):
        rank_stage3_arms([])
    with pytest.raises(ValueError, match="Duplicate arm_name"):
        rank_stage3_arms([h_rep, h_rep])
    with pytest.raises(ValueError, match="Control arm"):
        rank_stage3_arms([disjoint_rep], control_name="H")
    with pytest.raises(ValueError, match="shared prompt families"):
        rank_stage3_arms([h_rep, disjoint_rep], control_name="H")
