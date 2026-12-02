"""Standalone Stage 3 offline held-out feature-cache evaluator and arm ranking."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from glm_flash_drafter.objectives import compute_anchor_acceptance_proxy, paired_family_bootstrap


@dataclass(frozen=True)
class AnchorEvalRecord:
    """Single held-out verification anchor record for offline Stage 3 evaluation.

    Attributes:
        family_id: Prompt family identifier used for paired family-level bootstrap.
        domain: Prompt domain label (for example, ``"code"`` or ``"chat"``).
        context_len: Prefix token length at the verification anchor.
        full_eight_eligible: Whether the anchor has a full 8-token draft block eligible for
            primary ``S_tau`` aggregation. Censored blocks are tracked separately.
        overlaps: Per-position token-distribution overlaps ``1 - TV(p_target, p_draft)``.
    """

    family_id: str
    domain: str
    context_len: int
    full_eight_eligible: bool
    overlaps: tuple[float, ...]


@dataclass(frozen=True)
class OfflineArmReport:
    """Aggregated Stage 3 offline held-out evaluation report for one drafter arm.

    Attributes:
        arm_name: Identifier of the evaluated drafter arm.
        s_tau: Primary expected accepted tokens per verification step across eligible anchors.
        survival_by_pos: Mean cumulative acceptance survival probability at each draft position.
        mean_overlap_by_pos: Mean marginal overlap at each draft position.
        eligible_anchor_count: Count of ``full_eight_eligible`` anchors included in metrics.
        censored_block_count: Count of censored (non-eligible) blocks excluded from primary metrics.
        by_domain_s_tau: Mean ``S_tau`` stratified by prompt domain on eligible anchors.
        by_length_bin_s_tau: Mean ``S_tau`` stratified by context-length bin on eligible anchors.
        family_s_tau: Mean ``S_tau`` per prompt family on eligible anchors.
        family_eligible_counts: Eligible anchor count per family for weighted resampling.
        family_survival_by_pos: Mean cumulative survival by position within each family.
    """

    arm_name: str
    s_tau: float
    survival_by_pos: tuple[float, ...]
    mean_overlap_by_pos: tuple[float, ...]
    eligible_anchor_count: int
    censored_block_count: int
    by_domain_s_tau: dict[str, float]
    by_length_bin_s_tau: dict[str, float]
    family_s_tau: dict[str, float]
    family_eligible_counts: dict[str, int] = field(default_factory=dict)
    family_survival_by_pos: dict[str, tuple[float, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class ArmRankingRow:
    """Ranked Stage 3 arm summary with paired family bootstrap deltas against control.

    Attributes:
        rank: 1-based rank ordered by descending ``s_tau``, then descending
            ``delta_vs_control_lcb``, then ascending ``arm_name``.
        arm_name: Identifier of the evaluated drafter arm.
        s_tau: Primary ``S_tau`` on eligible held-out anchors.
        delta_vs_control_mean: Mean paired family-level ``S_tau`` delta vs control (0.0 for
            control).
        delta_vs_control_lcb: Lower bootstrap confidence bound of paired delta vs control.
        delta_vs_control_ucb: Upper bootstrap confidence bound of paired delta vs control.
        survival_by_pos: Mean cumulative acceptance survival probability at each draft position.
    """

    rank: int
    arm_name: str
    s_tau: float
    delta_vs_control_mean: float
    delta_vs_control_lcb: float
    delta_vs_control_ucb: float
    survival_by_pos: tuple[float, ...]


def _group_s_tau(
    records: Sequence[AnchorEvalRecord],
    key_fn: Callable[[AnchorEvalRecord], str],
) -> dict[str, float]:
    grouped: dict[str, list[tuple[float, ...]]] = {}
    for record in records:
        grouped.setdefault(key_fn(record), []).append(record.overlaps)
    return {key: compute_anchor_acceptance_proxy(grouped[key]).s_tau for key in sorted(grouped)}


def summarize_offline_arm(
    arm_name: str,
    records: Sequence[AnchorEvalRecord],
    long_context_threshold: int = 2048,
) -> OfflineArmReport:
    """Summarize held-out feature-cache anchor records for a single Stage 3 arm.

    Computes ``s_tau``, per-position survival and overlap, domain stratification, context-length
    binning (``f"<={long_context_threshold}"`` vs ``f">{long_context_threshold}"``), and
    per-family ``s_tau`` strictly on ``full_eight_eligible`` records while tracking censored
    blocks separately.

    Args:
        arm_name: Non-empty arm identifier.
        records: Held-out verification anchor records for this arm.
        long_context_threshold: Positive context-length boundary separating short and long bins.

    Returns:
        Frozen ``OfflineArmReport`` containing primary and stratified metrics.
    """
    if not arm_name:
        message = "arm_name must be non-empty."
        raise ValueError(message)
    if long_context_threshold <= 0:
        message = f"long_context_threshold must be positive, got {long_context_threshold}."
        raise ValueError(message)

    eligible_records = [record for record in records if record.full_eight_eligible]
    censored_block_count = len(records) - len(eligible_records)
    if not eligible_records:
        message = "At least one full_eight_eligible record is required."
        raise ValueError(message)

    primary = compute_anchor_acceptance_proxy([record.overlaps for record in eligible_records])
    short_bin = f"<={long_context_threshold}"
    long_bin = f">{long_context_threshold}"

    family_overlaps: dict[str, list[tuple[float, ...]]] = {}
    for record in eligible_records:
        family_overlaps.setdefault(record.family_id, []).append(record.overlaps)
    family_metrics = {
        key: compute_anchor_acceptance_proxy(rows) for key, rows in family_overlaps.items()
    }
    return OfflineArmReport(
        arm_name=arm_name,
        s_tau=primary.s_tau,
        survival_by_pos=primary.survival_by_pos,
        mean_overlap_by_pos=primary.mean_overlap_by_pos,
        eligible_anchor_count=len(eligible_records),
        censored_block_count=censored_block_count,
        by_domain_s_tau=_group_s_tau(eligible_records, lambda rec: rec.domain),
        by_length_bin_s_tau=_group_s_tau(
            eligible_records,
            lambda rec: short_bin if rec.context_len <= long_context_threshold else long_bin,
        ),
        family_s_tau={key: metric.s_tau for key, metric in family_metrics.items()},
        family_eligible_counts={key: len(rows) for key, rows in family_overlaps.items()},
        family_survival_by_pos={
            key: metric.survival_by_pos for key, metric in family_metrics.items()
        },
    )


def _paired_deltas_vs_control(
    report: OfflineArmReport,
    control: OfflineArmReport,
    seed: int,
) -> tuple[float, float, float]:
    if report.arm_name == control.arm_name:
        return (0.0, 0.0, 0.0)
    shared_families = sorted(set(report.family_s_tau) & set(control.family_s_tau))
    if not shared_families:
        message = (
            f"Arm {report.arm_name!r} and control arm {control.arm_name!r} "
            "have no shared prompt families."
        )
        raise ValueError(message)
    deltas = {
        family_id: report.family_s_tau[family_id] - control.family_s_tau[family_id]
        for family_id in shared_families
    }
    interval = paired_family_bootstrap(deltas, seed=seed)
    return (interval.mean, interval.lower_bound, interval.upper_bound)


def rank_stage3_arms(
    reports: Sequence[OfflineArmReport],
    control_name: str = "H",
    seed: int = 42,
) -> list[ArmRankingRow]:
    """Rank Stage 3 offline arm reports against a control arm using paired family bootstrap.

    Args:
        reports: Non-empty sequence of unique-arm ``OfflineArmReport`` instances.
        control_name: Name of the control arm present in ``reports`` (defaults to ``"H"``).
        seed: Deterministic RNG seed passed to ``paired_family_bootstrap``.

    Returns:
        List of ``ArmRankingRow`` sorted descending by ``s_tau``, then descending by
        ``delta_vs_control_lcb``, then ascending by ``arm_name``.
    """
    if not reports:
        message = "reports must be non-empty."
        raise ValueError(message)

    by_name: dict[str, OfflineArmReport] = {}
    for report in reports:
        if report.arm_name in by_name:
            message = f"Duplicate arm_name in reports: {report.arm_name!r}."
            raise ValueError(message)
        by_name[report.arm_name] = report

    control = by_name.get(control_name)
    if control is None:
        message = f"Control arm {control_name!r} not found in reports."
        raise ValueError(message)

    scored: list[tuple[OfflineArmReport, float, float, float]] = [
        (report, *_paired_deltas_vs_control(report, control, seed)) for report in reports
    ]
    scored.sort(key=lambda item: (-item[0].s_tau, -item[2], item[0].arm_name))

    return [
        ArmRankingRow(
            rank=rank,
            arm_name=report.arm_name,
            s_tau=report.s_tau,
            delta_vs_control_mean=delta_mean,
            delta_vs_control_lcb=delta_lcb,
            delta_vs_control_ucb=delta_ucb,
            survival_by_pos=report.survival_by_pos,
        )
        for rank, (report, delta_mean, delta_lcb, delta_ucb) in enumerate(scored, start=1)
    ]


__all__ = [
    "AnchorEvalRecord",
    "ArmRankingRow",
    "OfflineArmReport",
    "rank_stage3_arms",
    "summarize_offline_arm",
]
