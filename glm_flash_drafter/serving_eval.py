"""Stage 4 vLLM rollback qualification matrix, acceptance metrics, and speedup benchmark plan."""

from collections.abc import Sequence
from dataclasses import dataclass

from glm_flash_drafter.features import FeatureSet
from glm_flash_drafter.regeneration import GLM_STOP_TOKEN_IDS

DEFAULT_BLOCK_SIZE = 8
TARGET_VERIFY_ROWS = DEFAULT_BLOCK_SIZE + 1
DSA_POOL_SLOTS: tuple[int, ...] = (0, 1, 2, 3)
SHORT_LONG_CONTEXT_BASE = 2_560
LONG_CONTEXT_32K_BASE = 32_768
GREEDY_TEMPERATURE = 0.0
GREEDY_TOP_P = 1.0
SAMPLED_TEMPERATURE = 1.0
SAMPLED_TOP_P = 0.95

STAGE4_BENCHMARK_BUCKETS: tuple[str, ...] = ("code", "chat", "long_context_4k_48k")
STAGE4_MIN_PROMPTS_PER_BUCKET = 100
STAGE4_INTERLEAVED_ROUNDS = 5
STAGE4_CONCURRENCIES: tuple[int, ...] = (1, 4, 16, 32)
STAGE4_CAPTURE_ATTRIBUTION_STEPS: tuple[str, ...] = (
    "target_only",
    "target_plus_capture_hook",
    "target_plus_feature_projection_transport",
    "full_speculative_decode",
)


def _require_positive(value: int, name: str) -> None:
    if value <= 0:
        message = f"{name} must be positive, got {value}."
        raise ValueError(message)


@dataclass(frozen=True)
class CycleAcceptanceRecord:
    """Observed draft-verification outcome for a single speculative decoding cycle.

    Attributes:
        proposed_draft_tokens: Number of draft tokens submitted to target verification.
        accepted_draft_tokens: Number of proposed draft tokens accepted by the target model.
        stopped_on_accepted_token: Whether an accepted draft token ended generation,
            suppressing the target model's bonus token.
    """

    proposed_draft_tokens: int
    accepted_draft_tokens: int
    stopped_on_accepted_token: bool

    def __post_init__(self) -> None:
        """Validate draft counts and stop-token consistency."""
        _require_positive(self.proposed_draft_tokens, "proposed_draft_tokens")
        if not 0 <= self.accepted_draft_tokens <= self.proposed_draft_tokens:
            message = (
                "accepted_draft_tokens must be in "
                f"[0, {self.proposed_draft_tokens}], got {self.accepted_draft_tokens}."
            )
            raise ValueError(message)
        if self.stopped_on_accepted_token and self.accepted_draft_tokens == 0:
            message = "stopped_on_accepted_token cannot be True when accepted_draft_tokens is 0."
            raise ValueError(message)

    @property
    def committed_progress(self) -> int:
        """Return total tokens committed in this cycle, including any target bonus token."""
        if self.stopped_on_accepted_token:
            return self.accepted_draft_tokens
        return self.accepted_draft_tokens + 1


@dataclass(frozen=True)
class AcceptanceBreakdown:
    """Aggregate acceptance and per-position survival statistics across decoding cycles.

    Attributes:
        num_cycles: Total speculative decoding cycles summarized.
        mean_accepted_draft: Mean accepted draft tokens per cycle.
        mean_committed_progress: Mean committed tokens per cycle (accepted plus bonus when
            generation did not stop on an accepted draft token).
        marginal_survival_by_pos: Fraction of eligible cycles surviving past each draft slot.
        conditional_accept_by_pos: Fraction of cycles reaching each draft slot that accept it.
    """

    num_cycles: int
    mean_accepted_draft: float
    mean_committed_progress: float
    marginal_survival_by_pos: tuple[float, ...]
    conditional_accept_by_pos: tuple[float, ...]


@dataclass(frozen=True)
class RollbackQualificationCase:
    """One Gate 4a vLLM rollback and parity qualification test case.

    Attributes:
        case_id: Unique stable identifier for the qualification case.
        verify_rows: Total rows passed to target verification (target token plus draft block).
        accepted_draft_tokens: Simulated number of accepted draft tokens (``0..verify_rows - 1``).
        prefix_mod_4: Prefix length modulo 4, exercising hybrid DSA/linear slot alignment.
        context_len: Prompt/prefix context length in tokens.
        stop_token_id: GLM stop token ID triggered during verification, or ``None``.
        dsa_pool_slot: DSA pool slot index (``0..3``) aligned with the rollback boundary.
        temperature: Sampling temperature for target verification.
        top_p: Nucleus sampling cumulative probability threshold.
    """

    case_id: str
    verify_rows: int
    accepted_draft_tokens: int
    prefix_mod_4: int
    context_len: int
    stop_token_id: int | None
    dsa_pool_slot: int
    temperature: float
    top_p: float

    def __post_init__(self) -> None:
        """Validate rollback case bounds and stop-token membership."""
        if not self.case_id:
            message = "case_id must be a non-empty string."
            raise ValueError(message)
        _require_positive(self.verify_rows, "verify_rows")
        if not 0 <= self.accepted_draft_tokens < self.verify_rows:
            message = (
                "accepted_draft_tokens must be in "
                f"[0, {self.verify_rows - 1}], got {self.accepted_draft_tokens}."
            )
            raise ValueError(message)
        if self.prefix_mod_4 not in DSA_POOL_SLOTS:
            message = f"prefix_mod_4 must be in {DSA_POOL_SLOTS}, got {self.prefix_mod_4}."
            raise ValueError(message)
        _require_positive(self.context_len, "context_len")
        if self.stop_token_id is not None and self.stop_token_id not in GLM_STOP_TOKEN_IDS:
            message = (
                f"stop_token_id must be in {sorted(GLM_STOP_TOKEN_IDS)}, got {self.stop_token_id}."
            )
            raise ValueError(message)
        if self.dsa_pool_slot not in DSA_POOL_SLOTS:
            message = f"dsa_pool_slot must be in {DSA_POOL_SLOTS}, got {self.dsa_pool_slot}."
            raise ValueError(message)
        if self.temperature < 0.0:
            message = f"temperature must be non-negative, got {self.temperature}."
            raise ValueError(message)
        if not 0.0 < self.top_p <= 1.0:
            message = f"top_p must be in (0, 1], got {self.top_p}."
            raise ValueError(message)


@dataclass(frozen=True)
class BenchmarkPlan:
    """Stage 4 end-to-end vLLM serving speedup and capture-overhead benchmark plan.

    Attributes:
        finalists: Finalist drafter feature sets selected for Stage 4 serving evaluation.
        requires_custom_separate_stream_hook: Whether any finalist consumes non-mean mHC streams
            and therefore requires a custom separate-stream capture hook in vLLM.
        buckets: Prompt evaluation buckets covered by the benchmark.
        min_prompts_per_bucket: Minimum prompts evaluated per bucket.
        interleaved_rounds: Number of interleaved A/B rounds to control thermal/system drift.
        concurrencies: Request concurrency levels benchmarked for throughput and latency.
        capture_attribution_steps: Ordered 4-step breakdown isolating capture vs drafter overhead.
        use_forced_acceptance: Must remain ``False`` so Stage 4 reports natural acceptance only.
    """

    finalists: tuple[FeatureSet, ...]
    requires_custom_separate_stream_hook: bool
    buckets: tuple[str, ...] = STAGE4_BENCHMARK_BUCKETS
    min_prompts_per_bucket: int = STAGE4_MIN_PROMPTS_PER_BUCKET
    interleaved_rounds: int = STAGE4_INTERLEAVED_ROUNDS
    concurrencies: tuple[int, ...] = STAGE4_CONCURRENCIES
    capture_attribution_steps: tuple[str, ...] = STAGE4_CAPTURE_ATTRIBUTION_STEPS
    use_forced_acceptance: bool = False


def _position_survival_rates(
    records: Sequence[CycleAcceptanceRecord],
    pos: int,
) -> tuple[float, float]:
    eligible = sum(1 for r in records if r.proposed_draft_tokens > pos)
    reached = sum(
        1 for r in records if r.proposed_draft_tokens > pos and r.accepted_draft_tokens >= pos
    )
    survived = sum(
        1 for r in records if r.proposed_draft_tokens > pos and r.accepted_draft_tokens > pos
    )
    marginal = survived / eligible if eligible > 0 else 0.0
    conditional = survived / reached if reached > 0 else 0.0
    return marginal, conditional


def summarize_decoding_acceptance(
    records: Sequence[CycleAcceptanceRecord],
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> AcceptanceBreakdown:
    """Compute exact acceptance, committed progress, and per-position survival metrics.

    Args:
        records: Non-empty sequence of per-cycle speculative decoding outcomes.
        block_size: Draft block length defining the number of positions reported.

    Returns:
        Aggregated acceptance breakdown across all supplied cycles.
    """
    _require_positive(block_size, "block_size")
    if not records:
        message = "records must be non-empty."
        raise ValueError(message)

    num_cycles = len(records)
    mean_accepted_draft = sum(r.accepted_draft_tokens for r in records) / num_cycles
    mean_committed_progress = sum(r.committed_progress for r in records) / num_cycles

    marginal: list[float] = []
    conditional: list[float] = []
    for pos in range(block_size):
        pos_marginal, pos_conditional = _position_survival_rates(records, pos)
        marginal.append(pos_marginal)
        conditional.append(pos_conditional)

    return AcceptanceBreakdown(
        num_cycles=num_cycles,
        mean_accepted_draft=mean_accepted_draft,
        mean_committed_progress=mean_committed_progress,
        marginal_survival_by_pos=tuple(marginal),
        conditional_accept_by_pos=tuple(conditional),
    )


def build_gate4a_qualification_matrix() -> tuple[RollbackQualificationCase, ...]:
    """Build the Gate 4a vLLM rollback and parity qualification matrix.

    Covers all 9 target verification rows (``accepted_draft_tokens`` in ``0..8``),
    all four ``prefix_mod_4`` alignments, context lengths from ``>2048`` through
    ``>=32_768``, every GLM stop token ID across all four DSA pool slots, and
    both greedy (``T=0``) and nucleus-sampled (``T=1.0, top_p=0.95``) decoding.

    Returns:
        Deterministic tuple of rollback qualification cases.
    """
    cases: list[RollbackQualificationCase] = []

    for accepted in range(TARGET_VERIFY_ROWS):
        slot = accepted % len(DSA_POOL_SLOTS)
        cases.append(
            RollbackQualificationCase(
                case_id=f"sweep_a{accepted}_mod{slot}_greedy",
                verify_rows=TARGET_VERIFY_ROWS,
                accepted_draft_tokens=accepted,
                prefix_mod_4=slot,
                context_len=SHORT_LONG_CONTEXT_BASE + slot,
                stop_token_id=None,
                dsa_pool_slot=slot,
                temperature=GREEDY_TEMPERATURE,
                top_p=GREEDY_TOP_P,
            )
        )

    long_context_accepts = (0, 3, 6, DEFAULT_BLOCK_SIZE)
    for slot, accepted in zip(DSA_POOL_SLOTS, long_context_accepts, strict=True):
        cases.append(
            RollbackQualificationCase(
                case_id=f"long32k_a{accepted}_mod{slot}_sampled",
                verify_rows=TARGET_VERIFY_ROWS,
                accepted_draft_tokens=accepted,
                prefix_mod_4=slot,
                context_len=LONG_CONTEXT_32K_BASE + slot,
                stop_token_id=None,
                dsa_pool_slot=slot,
                temperature=SAMPLED_TEMPERATURE,
                top_p=SAMPLED_TOP_P,
            )
        )

    for stop_index, stop_token_id in enumerate(sorted(GLM_STOP_TOKEN_IDS)):
        for slot in DSA_POOL_SLOTS:
            accepted = 1 + ((stop_index * len(DSA_POOL_SLOTS) + slot) % DEFAULT_BLOCK_SIZE)
            is_sampled = (stop_index + slot) % 2 == 1
            cases.append(
                RollbackQualificationCase(
                    case_id=f"stop_{stop_token_id}_slot{slot}",
                    verify_rows=TARGET_VERIFY_ROWS,
                    accepted_draft_tokens=accepted,
                    prefix_mod_4=slot,
                    context_len=SHORT_LONG_CONTEXT_BASE + slot,
                    stop_token_id=stop_token_id,
                    dsa_pool_slot=slot,
                    temperature=SAMPLED_TEMPERATURE if is_sampled else GREEDY_TEMPERATURE,
                    top_p=SAMPLED_TOP_P if is_sampled else GREEDY_TOP_P,
                )
            )

    return tuple(cases)


def build_stage4_benchmark_plan(finalists: Sequence[FeatureSet]) -> BenchmarkPlan:
    """Build the Stage 4 serving speedup and capture-overhead benchmark plan.

    Args:
        finalists: Non-empty sequence of finalist drafter feature sets.

    Returns:
        BenchmarkPlan configured for natural-acceptance vLLM evaluation and
        4-step capture-overhead attribution.
    """
    finalist_tuple = tuple(finalists)
    if not finalist_tuple:
        message = "finalists must be non-empty."
        raise ValueError(message)

    requires_hook = any(
        slot.stream_mode != "raw_mean" for arm in finalist_tuple for slot in arm.slots
    )
    return BenchmarkPlan(
        finalists=finalist_tuple,
        requires_custom_separate_stream_hook=requires_hook,
    )


__all__ = [
    "DEFAULT_BLOCK_SIZE",
    "DSA_POOL_SLOTS",
    "STAGE4_BENCHMARK_BUCKETS",
    "STAGE4_CAPTURE_ATTRIBUTION_STEPS",
    "STAGE4_CONCURRENCIES",
    "STAGE4_INTERLEAVED_ROUNDS",
    "STAGE4_MIN_PROMPTS_PER_BUCKET",
    "TARGET_VERIFY_ROWS",
    "AcceptanceBreakdown",
    "BenchmarkPlan",
    "CycleAcceptanceRecord",
    "RollbackQualificationCase",
    "build_gate4a_qualification_matrix",
    "build_stage4_benchmark_plan",
    "summarize_decoding_acceptance",
]
