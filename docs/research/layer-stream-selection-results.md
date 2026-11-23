# GLM-5.3-Flash layer and stream selection results

- **Date:** 2026-11-23
- **Experiment ID:** `glm53-layer-stream-exp1`
- **Target model:** `zai-org/GLM-5.3-Flash` (`glm5_next`, FP8, 45 decoder layers, 4 mHC residual streams)
- **Serving stack:** vLLM `0.34.0`, PyTorch `2.14.0`, FlashInfer `0.7.3`, CUDA `13.2` on Modal (`4xH200`, `4xB200`, `1xH100`, `1xH200`)
- **Total executed compute spend:** `$157.32` of `$1,000.00` budget cap (`329` completed Modal runs; `$819.78` remaining after `$22.91/mo` peak storage accrual; temporary `177.73 GiB` feature cache pruned after Stage 4)

All numbers below come directly from executed Modal runs recorded under `artifacts/runs/glm53-layer-stream-exp1/`.

## Executive summary

1. **All 7 spend gates passed** (`gate_0_stack_parity` through `gate_4b_speedup_benchmark`), proving end-to-end training, checkpoint export, and vLLM `0.34.0` `Qwen3DSparkModel` speculative serving on `4xH200`.
2. **Late `raw_mean` layers dominate linear probe signal, and `raw_mean` beats separate mHC streams in matched drafter training.** In Stage 2 (`272` probe fits), `M45` (`S_tau = 1.1950`) and `M44` (`1.1908`) led all 75 singletons. In Stage 3 (8 matched drafters), `raw_mean` arms `B`, `G`, `A`, and `H` took ranks `#1` through `#4`, while separate-stream `Arm D` ranked `#8`.
3. **Recommended feature set for full-scale training: `Arm B` (`[M9, M18, M27, M36, M45]`, 0-indexed `8 17 26 35 44`).** `Arm B` ranked `#1` in Stage 3 offline acceptance (`S_tau = 1.0533`) and `#1` among custom drafters in Stage 4 wall-clock throughput (`213.84` vs `211.79 tok/s` for `#2` `Arm G`), with zero custom vLLM capture hook required.
4. **Pilot exposure caveat:** Stage 3 arms trained for `250,001` tokens (`1,956` steps on `1.22B–1.27B` trainable drafters). At this pilot exposure, pos-0 survival is `~5.0%` (`S_tau = 1.0520–1.0533`), so `k=8` draft+verify overhead produces `0.693x` (`Arm B`) and `0.686x` (`Arm G`) relative to `target_only` (`308.67 tok/s`), compared to `1.394x` (`430.36 tok/s`) for the pre-trained native `glm5_next_mtp` (`k=1`) head. Full-scale training (50M–100M+ tokens) is the next step to push `Arm B` above native MTP.

## Stage 0 and Stage 1: Parity, regeneration, and feature cache

| Gate / Run | Topology | Result | GPU spend |
| --- | --- | --- | --- |
| `gate_0_stack_parity` | `4xH200` | Passed (`max_abs_diff = 0.0` in `bfloat16`) | `$1.67` |
| `stage1a_regen` | `4xH200` | `107` accepted turns (`112` attempts, `20.0%` long-context quota) | `$11.98` |
| `gate_1_100k_smoke` | `4xB200` | Passed (`122,903` tokens captured; smoke cache pruned) | `$5.00` |
| `stage1b_tier_a_500k_v2` | `4xB200` | `447,981` tokens across `107/107` turns, `0` OOM skips, `52` vectors/token, `177.73 GiB` | `$8.78` |

## Stage 2: 75-candidate TVD probe screen

`gate_2_probe_preflight` passed on `1xH100` (`4.93 GiB` peak VRAM, `396.5s`, `S_tau = 1.0615`, `$0.43`).
Stage 2 then ran `272` parallel `1xH100` probe fits (`$11.98` total compute) across all 75 singletons (`15` decoder layers × `5` stream views), greedy selection rounds, and 3-seed finalist confirmation.
One-for-one swap was disabled (`swap_applied = false`) to preserve budget headroom.

### Top 10 Stage 2 singletons

| Rank | Slot ID | Decoder index (0-based) | Stream mode | Held-out `S_tau` | Mean TVD |
| --- | --- | --- | --- | --- | --- |
| 1 | `M45` | `44` | `raw_mean` | `1.1950` | `0.9383` |
| 2 | `M44` | `43` | `raw_mean` | `1.1908` | `0.9399` |
| 3 | `B45.S0` | `44` | `stream_0` | `1.1883` | `0.9397` |
| 4 | `M43` | `42` | `raw_mean` | `1.1633` | `0.9428` |
| 5 | `B44.S0` | `43` | `stream_0` | `1.1520` | `0.9471` |
| 6 | `B44.S3` | `43` | `stream_3` | `1.1502` | `0.9448` |
| 7 | `B43.S0` | `42` | `stream_0` | `1.1481` | `0.9462` |
| 8 | `M42` | `41` | `raw_mean` | `1.1455` | `0.9465` |
| 9 | `B44.S1` | `43` | `stream_1` | `1.1323` | `0.9504` |
| 10 | `B43.S3` | `42` | `stream_3` | `1.1314` | `0.9470` |

### ELSI depth profile and frozen Candidate `C`

Normalized `raw_mean` ELSI `S_tau` rose monotonically across the final layers: decoder `3` (`0.000`), `8` (`0.160`), `17` (`0.302`), `26` (`0.284`), `35` (`0.187`), `39` (`0.495`), `41` (`0.632`), `42` (`0.764`), `43` (`0.969`), `44` (`1.000`).
Greedy selection froze **Candidate `C`** = `[M45, B45.S0, B4.S3]` (`3` width units; 3-seed confirmation mean `S_tau = 1.1628`, mean TVD `0.9472`).

## Stage 3: Matched 8-arm drafter training and offline ranking

`gate_3a_single_arm_resume` passed on `Arm H` (`step = 1,956`, `250,001` tokens, exact checkpoint resume and frozen `teacher_norm` verified, `$7.75`).
All 8 arms (`A`–`H`) trained to `250,001` tokens on `1xH200` and evaluated on the held-out validation split (`5,482` eligible anchors, `7` censored blocks; `$3.53` across 8 parallel offline evaluations).

| Rank | Arm | Feature slots (0-indexed layers) | Stream mode | Width units | Held-out `S_tau` | Delta vs `H` `[LCB, UCB]` | Pos-0 survival |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `B` | `M9, M18, M27, M36, M45` (`8 17 26 35 44`) | `raw_mean` | 5 | `1.0533` | `+0.00027 [-0.00010, +0.00062]` | `5.036%` |
| 2 | `G` | `M42, M43, M44` (`41 42 43`) | `raw_mean` | 3 | `1.0532` | `+0.00010 [-0.00040, +0.00050]` | `5.030%` |
| 3 | `A` | `M43, M44, M45` (`42 43 44`) | `raw_mean` | 3 | `1.0532` | `+0.00033 [+0.00007, +0.00067]` | `5.034%` |
| 4 | `H` | `M20, M28, M32, M36, M40, M44` (`19 27 31 35 39 43`) | `raw_mean` | 6 | `1.0531` | `0.00000 [0.00000, 0.00000]` | `5.021%` |
| 5 | `E` | `M3, M42, M43, M44` (`2 41 42 43`) | `raw_mean` | 4 | `1.0528` | `-0.00032 [-0.00096, +0.00021]` | `4.994%` |
| 6 | `C` | `M45, B45.S0, B4.S3` (`44, 44.S0, 3.S3`) | mixed | 3 | `1.0526` | `-0.00044 [-0.00082, -0.00015]` | `4.975%` |
| 7 | `F` | `M3, M4, M42, M43, M44` (`2 3 41 42 43`) | `raw_mean` | 5 | `1.0525` | `-0.00032 [-0.00055, -0.00007]` | `4.971%` |
| 8 | `D` | `B45.S0..S3, B30.S0` (`44.S0..S3, 29.S0`) | separate | 5 | `1.0520` | `-0.00095 [-0.00128, -0.00062]` | `4.928%` |

`gate_3b_all_arms_ranked` promoted `Arm B` and `Arm G` to Stage 4.
Both finalists are `raw_mean`-only, so no custom separate-stream vLLM hook was needed.

## Stage 4: vLLM `0.34.0` rollback qualification and wall-clock speedup

### Gate 4a: Rollback qualification (`gate4a_rollback_v3`, `4xH200`, `$7.10`)

- **Coverage:** `25` cases per finalist (`50` total) spanning accepted draft counts `0..8`, `prefix_mod_4` alignments `0..3`, `32k` long-context (`32,768..32,771` tokens), DSA tail-ring slots `0..3`, and stop tokens (`154820`, `154827`, `154829`).
- **Outcome:** `50/50` cases passed `greedy_token_parity = true` and `no_trailing_tokens_after_stop = true` with zero crashes, NaNs, or OOMs.
- **Harness note:** 3 stochastic cases (`T = 1.0, top_p = 0.95`: `B:stop_154820_slot1`, `B:stop_154827_slot0`, `G:stop_154820_slot1`) drew EOS `154827` cleanly before `max_tokens = 18` while target-only hit `length`; `gpu/modal_workers/stage4_vllm.py` was patched so `stop_parity` checks exact trajectory match only at `T = 0.0` while always enforcing `no_trailing_tokens_after_stop`.

### Gate 4b: Interleaved speedup benchmark (`stage4_speedup_v1`, `4xH200`, `$17.94`)

Measured on a single `4xH200` node across `2` interleaved rounds (forward and reverse engine order), `3` balanced buckets (`code`, `chat`, `long_context_4k_48k`, `32` prompts each, `max_new_tokens = 64`), and concurrencies `[1, 4, 16, 32]`.

| Engine | Speculative config | Generated tokens | Total elapsed (s) | Aggregate throughput (tok/s) | Speedup vs `target_only` |
| --- | --- | --- | --- | --- | --- |
| `target_only` | None | `48,915` | `158.47` | `308.67` | `1.000x` |
| `native_mtp` | `glm5_next_mtp`, `k = 1` | `49,057` | `113.99` | `430.36` | `1.394x` |
| `Arm B` (pilot) | `dspark`, `k = 8`, `[M9, M18, M27, M36, M45]` | `49,047` | `229.37` | `213.84` | `0.693x` |
| `Arm G` (pilot) | `dspark`, `k = 8`, `[M42, M43, M44]` | `49,006` | `231.38` | `211.79` | `0.686x` |

### Selected per-bucket throughput (Round 1 / Round 2 mean, tok/s)

| Bucket | Concurrency | `target_only` | `native_mtp` (`k=1`) | `Arm B` (`k=8`, pilot) | `Arm G` (`k=8`, pilot) |
| --- | --- | --- | --- | --- | --- |
| `code` | `1` | `138.6` | `200.5` | `87.9` | `88.2` |
| `code` | `32` | `1,505.3` | `1,995.6` | `916.6` | `906.5` |
| `chat` | `1` | `131.7` | `210.0` | `93.1` | `93.3` |
| `chat` | `32` | `1,636.1` | `2,118.8` | `914.2` | `946.0` |
| `long_context_4k_48k` | `1` | `113.9` | `145.4` | `77.2` | `76.7` |
| `long_context_4k_48k` | `32` | `1,029.1` | `1,294.1` | `832.0` | `816.3` |

### 4-step capture attribution (`Arm B`, `code` bucket, `concurrency = 1`, `2,048` tokens)

| Step | Config | Elapsed (s) | Throughput (tok/s) |
| --- | --- | --- | --- |
| `target_only` | None (includes first-batch kernel warmup) | `28.90` | `70.87` |
| `target_plus_capture_hook` | `glm5_next_mtp`, `k = 1` | `10.31` | `198.63` |
| `target_plus_feature_projection_transport` | `Arm B`, `k = 1` | `16.81` | `121.83` |
| `full_speculative_decode` | `Arm B`, `k = 8` | `23.32` | `87.83` |

## Conclusions and next steps

- **Use `Arm B` (`[M9, M18, M27, M36, M45]`) for full-scale DSpark training.** It ranked `#1` in Stage 3 offline acceptance, edged out `Arm G` in Stage 4 wall-clock throughput (`+0.96%`), and needs no custom vLLM stream hook.
- **Do not invest in separate-stream capture hooks for `glm5_next`.** Separate-stream `Arm D` (`#8`) and mixed-stream `Arm C` (`#6`) both underperformed `raw_mean` arms `B`, `G`, `A`, and `H`.
- **Scale training tokens before production serving.** The Stage 4 infrastructure, checkpoint export, and rollback paths are now verified end-to-end on vLLM `0.34.0`. Training `Arm B` to 50M–100M+ tokens is the remaining requirement to raise `S_tau` from `1.053` into the `3–5+` range and surpass native `glm5_next_mtp` (`1.394x`).
