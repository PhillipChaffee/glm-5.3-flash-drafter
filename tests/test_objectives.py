import math

import pytest

from glm_flash_drafter.objectives import (
    BLOCK_SIZE,
    CE_WEIGHT,
    CONF_WEIGHT,
    TV_WEIGHT,
    BootstrapInterval,
    LossSummary,
    ProxyMetrics,
    compute_anchor_acceptance_proxy,
    compute_tv_distance,
    compute_weighted_loss_components,
    paired_family_bootstrap,
    position_decay_weights,
)


def test_objective_constants() -> None:
    assert BLOCK_SIZE == 8
    assert math.isclose(CE_WEIGHT, 0.1, rel_tol=1e-9)
    assert math.isclose(TV_WEIGHT, 0.9, rel_tol=1e-9)
    assert math.isclose(CONF_WEIGHT, 1.0, rel_tol=1e-9)


def test_true_tv_s_tau_valid_count_loss_and_family_bootstrap() -> None:
    assert math.isclose(compute_tv_distance([0.8, 0.2], [0.5, 0.5]), 0.3, rel_tol=1e-9)
    assert math.isclose(compute_anchor_acceptance_proxy([[0.90, 0.50]]).s_tau, 2.350, rel_tol=1e-9)
    assert math.isclose(compute_anchor_acceptance_proxy([[0.65, 0.80]]).s_tau, 2.170, rel_tol=1e-9)
    assert math.isclose(
        compute_anchor_acceptance_proxy([[1.0, 1.0], [0.0, 0.0]]).s_tau, 2.0, rel_tol=1e-9
    )
    weights = position_decay_weights(8)
    assert math.isclose(weights[0], 1.0)
    assert math.isclose(weights[4], math.exp(-1.0))
    summary = compute_weighted_loss_components([1.0, 1.0], [0.5, 0.5], [0.2, 0.2], [1, 1])
    assert math.isclose(summary.token_loss, (0.55 * (weights[0] + weights[1])) / 2.0, rel_tol=1e-9)
    assert math.isclose(summary.conf_loss, (0.2 * (weights[0] + weights[1])) / 2.0, rel_tol=1e-9)
    assert math.isclose(
        summary.total_loss, summary.token_loss + CONF_WEIGHT * summary.conf_loss, rel_tol=1e-9
    )
    ci = paired_family_bootstrap(
        {f"fam_{i}": 0.05 + 0.001 * i for i in range(40)}, num_resamples=1000, seed=42
    )
    assert ci.lower_bound > 0.04
    assert ci.mean > ci.lower_bound


def test_position_decay_weights_default_and_validation() -> None:
    weights = position_decay_weights()
    assert len(weights) == BLOCK_SIZE
    assert math.isclose(weights[0], 1.0, rel_tol=1e-12)
    assert math.isclose(weights[7], math.exp(-7.0 / 4.0), rel_tol=1e-12)
    with pytest.raises(ValueError, match="block_size"):
        position_decay_weights(0)
    with pytest.raises(ValueError, match="block_size"):
        position_decay_weights(-3)


def test_compute_tv_distance_edge_cases() -> None:
    assert math.isclose(compute_tv_distance([0.25, 0.75], [0.25, 0.75]), 0.0, abs_tol=1e-12)
    assert math.isclose(compute_tv_distance([1.0, 0.0], [0.0, 1.0]), 1.0, rel_tol=1e-12)
    with pytest.raises(ValueError, match="non-empty"):
        compute_tv_distance([], [])
    with pytest.raises(ValueError, match="same length"):
        compute_tv_distance([0.5, 0.5], [1.0])


def test_compute_anchor_acceptance_proxy_details_and_validation() -> None:
    metrics = compute_anchor_acceptance_proxy([[0.90, 0.50], [0.65, 0.80]])
    assert isinstance(metrics, ProxyMetrics)
    assert math.isclose(metrics.s_tau, (2.350 + 2.170) / 2.0, rel_tol=1e-9)
    assert len(metrics.survival_by_pos) == 2
    assert math.isclose(metrics.survival_by_pos[0], (0.90 + 0.65) / 2.0, rel_tol=1e-9)
    assert math.isclose(metrics.survival_by_pos[1], (0.45 + 0.52) / 2.0, rel_tol=1e-9)
    assert math.isclose(metrics.mean_overlap_by_pos[0], (0.90 + 0.65) / 2.0, rel_tol=1e-9)
    assert math.isclose(metrics.mean_overlap_by_pos[1], (0.50 + 0.80) / 2.0, rel_tol=1e-9)

    with pytest.raises(ValueError, match="non-empty"):
        compute_anchor_acceptance_proxy([])
    with pytest.raises(ValueError, match="non-empty"):
        compute_anchor_acceptance_proxy([[]])
    with pytest.raises(ValueError, match="same length"):
        compute_anchor_acceptance_proxy([[0.8, 0.7], [0.9]])


def test_compute_weighted_loss_components_masking_and_validation() -> None:
    weights = position_decay_weights(3)
    summary = compute_weighted_loss_components(
        ce_per_pos=[2.0, 10.0, 1.0],
        tv_per_pos=[0.5, 9.0, 0.25],
        conf_bce_per_pos=[0.4, 5.0, 0.2],
        valid_mask=[True, False, True],
    )
    assert isinstance(summary, LossSummary)
    assert summary.valid_count == 2
    expected_token_num = weights[0] * (CE_WEIGHT * 2.0 + TV_WEIGHT * 0.5) + weights[2] * (
        CE_WEIGHT * 1.0 + TV_WEIGHT * 0.25
    )
    assert math.isclose(summary.token_loss, expected_token_num / 2.0, rel_tol=1e-9)
    assert math.isclose(
        summary.conf_loss, (weights[0] * 0.4 + weights[2] * 0.2) / 2.0, rel_tol=1e-9
    )
    assert math.isclose(
        summary.total_loss, summary.token_loss + CONF_WEIGHT * summary.conf_loss, rel_tol=1e-9
    )

    zero_valid = compute_weighted_loss_components([1.0, 2.0], [0.5, 0.5], [0.1, 0.2], [0, 0])
    assert zero_valid == LossSummary(token_loss=0.0, conf_loss=0.0, total_loss=0.0, valid_count=0)

    with pytest.raises(ValueError, match="non-empty"):
        compute_weighted_loss_components([], [], [], [])
    with pytest.raises(ValueError, match="same length"):
        compute_weighted_loss_components([1.0, 2.0], [0.5], [0.1, 0.2], [1, 1])


def test_paired_family_bootstrap_determinism_order_invariance_and_validation() -> None:
    deltas_a = {"fam_b": 0.20, "fam_a": 0.10, "fam_c": 0.30, "fam_d": 0.40}
    deltas_b = {"fam_d": 0.40, "fam_a": 0.10, "fam_c": 0.30, "fam_b": 0.20}
    ci_a = paired_family_bootstrap(deltas_a, num_resamples=500, alpha=0.05, seed=7)
    ci_b = paired_family_bootstrap(deltas_b, num_resamples=500, alpha=0.05, seed=7)
    assert isinstance(ci_a, BootstrapInterval)
    assert ci_a == ci_b
    assert ci_a.num_families == 4
    assert ci_a.num_resamples == 500
    assert math.isclose(ci_a.mean, 0.25, rel_tol=1e-9)
    assert ci_a.lower_bound <= ci_a.mean <= ci_a.upper_bound

    single = paired_family_bootstrap({"only": 0.125}, num_resamples=1, alpha=0.05, seed=0)
    assert math.isclose(single.mean, 0.125, rel_tol=1e-12)
    assert math.isclose(single.lower_bound, 0.125, rel_tol=1e-12)
    assert math.isclose(single.upper_bound, 0.125, rel_tol=1e-12)

    with pytest.raises(ValueError, match="non-empty"):
        paired_family_bootstrap({})
    with pytest.raises(ValueError, match="num_resamples"):
        paired_family_bootstrap({"a": 0.1}, num_resamples=0)
    with pytest.raises(ValueError, match="alpha"):
        paired_family_bootstrap({"a": 0.1}, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        paired_family_bootstrap({"a": 0.1}, alpha=1.0)
