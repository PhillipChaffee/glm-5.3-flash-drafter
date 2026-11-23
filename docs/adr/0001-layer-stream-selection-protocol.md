# ADR 0001: Layer and stream selection protocol for GLM-5.3-Flash DSpark

- **Status:** Accepted
- **Date:** 2026-11-23
- **Experiment ID:** `glm53-layer-stream-exp1`

## Context

`zai-org/GLM-5.3-Flash` (`glm5_next`) uses 4-stream Manifold-Constrained Hyper-Connections (mHC) across 45 decoder layers (0-indexed `0..44`) with hybrid KDA, DSA, and MoE blocks.
Before spending compute on a full-scale DSpark drafter training run, we needed an empirical answer to two questions:

1. Which target decoder layers and mHC residual streams give the highest held-out speculative acceptance?
2. Does exposing individual mHC streams (`stream_0`..`stream_3`) beat the built-in 4-stream mean (`raw_mean`) enough to justify a custom vLLM capture hook?

## Decisions

### 1. Prioritize vLLM `0.34.0` for Stage 1a regeneration and Stage 4 serving

We use vLLM `0.34.0` with `Glm5NextForConditionalGeneration` and native `Qwen3DSparkModel` (`method="dspark"`) instead of SGLang for this study.
vLLM already ships GLM-5.3-Flash hybrid KDA/conv rollback, 16-slot DSA tail-ring management, native `glm5_next_mtp` baseline support, and `dspark` hidden-state capture for `raw_mean` layers.
SGLang remains an open serving alternative tracked separately.

### 2. Run a 4-stage gated funnel under a hard `$1,000.00` experiment budget

We enforce a single-writer budget ledger (`glm_flash_drafter/budget.py`) and 7 sequential spend gates (`gate_0_stack_parity` through `gate_4b_speedup_benchmark`):

- **Stage 0–1 (Capture):** Verify stack parity (`Gate 0`), regenerate target-policy responses (`Stage 1a`), smoke-test capture (`Gate 1`), and write a reusable `v3` feature cache (`Stage 1b`).
- **Stage 2 (Probe screen):** Fit rank-256 total-variation-distance (TVD) bottleneck probes across all 75 depth/stream candidates (`15` layers × `5` stream views) and greedily construct Candidate `C`.
- **Stage 3 (Matched 8-arm training and offline eval):** Train 8 matched 5-layer dense Qwen3-style DSpark drafters (`A`–`H`, `1.22B–1.27B` trainable parameters, frozen `embed_tokens`, `lm_head`, and `teacher_norm`) on the same token budget and rank them by held-out expected accepted tokens (`S_tau`).
- **Stage 4 (vLLM rollback and speedup):** Qualify the top-2 finalists on a 25-case rollback matrix (`Gate 4a`) and benchmark interleaved wall-clock throughput against `target_only` and native `glm5_next_mtp` (`Gate 4b`).

### 3. Reuse `/experiment/cache_tier_a_500k` for Stage 3 via PyTorch `raw_mean` fast-path

Tier A captured 52 vectors per token (`447,981` tokens across `107` turns, `177.73 GiB`) covering all 15 probed layers and their individual mHC streams.
Instead of duplicating a separate Tier B capture on disk, Stage 3 reads `/experiment/cache_tier_a_500k` directly and computes `raw_mean` on the fly from the stored 4-stream slices (`resolve_fast_read_plan` / `decode_sample_features`).
After Stage 4 finished, we deleted `/cache_tier_a_500k` from Modal Volume v2 to stop ongoing storage charges.

### 4. Skip a custom separate-stream vLLM capture hook

In Stage 3, separate-stream `Arm D` (`[B45.S0..S3, B30.S0]`) ranked `#8` of `8`, and mixed-stream `Arm C` (`[M45, B45.S0, B4.S3]`) ranked `#6` of `8`.
Both top-2 finalists (`Arm B` and `Arm G`) use `raw_mean` exclusively (`requires_custom_separate_stream_hook=false`).
We therefore ship native vLLM `dspark` capture without adding a custom per-stream hook.

### 5. Export BF16 `Qwen3DSparkModel` checkpoints with `confidence_head_with_markov: true`

Because the target model runs in FP8 while the drafter trains in BF16 with a rank-256 Markov head and a `(4096 + 256) -> 1` confidence head, exported vLLM checkpoints must set:

- `"confidence_head_with_markov": true` so vLLM allocates `[1, 4352]` for `confidence_head`, and
- `"quantization_config.ignored_layers"` covering all draft layers, `fc`, `markov_head`, `confidence_head`, and `lm_head`.

### 6. Select `Arm B` (`[M9, M18, M27, M36, M45]`) for full-scale drafter training

`Arm B` ranked `#1` in Stage 3 offline acceptance (`S_tau = 1.0533`) and beat `#2` `Arm G` (`[M42, M43, M44]`) in Stage 4 wall-clock throughput (`213.84` vs `211.79 tok/s`, `+0.96%`), showing no measurable serving penalty from capturing 5 spread layers instead of 3 late layers.

## Consequences

- **Positive:** Full experiment completed all 7 gates for `$157.32` (`15.7%` of the `$1,000.00` cap), validated end-to-end vLLM `0.34.0` speculative execution and rollback parity, and avoided building an unnecessary custom stream hook.
- **Limitation:** Stage 3 arms trained for `250,001` tokens (`1,956` steps) as a matched pilot. At that exposure, `S_tau` separation across arms is narrow (`1.0520`–`1.0533`) and pilot `k=8` serving throughput (`0.693x`) trails target-only (`1.0x`) and native `glm5_next_mtp` (`1.394x`). Full-scale training (50M–100M+ tokens) is required to reach production speedup.
- **Follow-up:** Keep `Arm G` (`[M42, M43, M44]`, `12,288` `fc` input width) as the low-width fallback if a future full-scale run tests `fc` capacity tradeoffs.
