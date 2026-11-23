# Layer- and stream-selection experiment planning inputs

Building a sound plan for this layer-selection study requires a two-tier feature cache and strict qualification gates before full drafter training or speedup runs, because the repository currently holds only a checksum CLI and nine premises in the request diverge from the approved Issue #3 baseline, `glm5_next` indexing, and exact hardware footprint. Separating a broad four-stream screening cache on 500k tokens from a compact shortlist cache on 10M tokens cuts storage by up to 64%, keeps Stage 2 probes and Stage 3 drafters on single H100 or H200 GPUs, and reserves 4xH200 or 4xB200 nodes for generation, capture, and qualified Stage 4 serving.

## Premise flags and contract reconciliations

Nine technical or governance mismatches separate the request from the inspected repository contracts and pinned `glm5_next` code, and the plan must resolve each one up front.

| Premise in request | Inspected contract or source reality | Planning impact |
| --- | --- | --- |
| Probe the next 7 tokens | Public Qwen uses `block_size=7`, but Issue #3 locks 8 proposals (`a+1..a+8`) from anchor plus 7 masks | Align Stage 2 probes and Stage 3 drafters on 8 anchor-conditioned horizons |
| Train 4 named candidates plus 3 custom layer sets | Adding the approved Issue #3 control H (`[M20, M28, M32, M36, M40, M44]`) produces 8 arms | Budget Stage 3 for 8 matched arms unless arms are cut explicitly |
| Custom sets `2 41 42 43`, `2 3 41 42 43`, `41 42 43` | As 0-based decoders they hit DSA layers `3` and `43`, as 1-based `B_k`/`M_k` they hit zero DSA layers, and under both rules all three omit final decoder `44` | Lock 0-based decoder meaning before caching and keep decoder `44` represented by Arms A, B, and D |
| Store 4 streams at 10-12 depths | Covering the 7 user arms takes 11 core depths (12 with `B32`), missing control depths `19, 27, 39` (`M20, M28, M40`) | Capture 15 full-stream depths, or 12 full-stream depths plus 3 mean-only control slots |
| Choice is about information, not compute | 49 BF16 vectors per token (`401,408 B/tok`) is 7x larger than the 7-vector control (`3.65 TiB` at 10M tokens), and serving 4-stream export costs `4x` transport bytes plus deferred mHC work | Use a two-tier cache and run a 4-step serving capture-overhead attribution test |
| Standard hidden-state capture works at final layer | `output_hidden_states=True` replaces `hidden_states[45]` with collapsed, RMSNormed `last_hidden_state` `[B, T, 4096]` | Hook `model.model.language_model.layers[i]` directly and read `output[0]` for raw `B45` |
| Pinned Transformers loads `glm5_next` directly | Source inspection predicts `KeyError: 'deepseek_sparse_attention'` because `configuration_glm5_next.py` rewrites only `"full_attention"` to `"indexed_attention"` (unexecuted) | Normalize `text_config.layer_types` in memory before instantiation without editing frozen snapshots |
| Small-model hardware fits target workloads | Exact 62-shard headers measure `321.32B` parameters and `328.33 GB` (`305.78 GiB`) native FP8 weights (`642.65 GB` hypothetical all-BF16) | `1xB200` (`180 GB`) and `2xH200` (`282 GB`) cannot load the target, so use `4xH200`/`4xB200` for target passes and selective `2.54 GB` loading on `1xH100`/`1xH200` for Stages 2 and 3 |
| Pipeline is ready to execute on existing repo code | `glm_flash_drafter/` holds only a checksum CLI, Issues `#4`, `#5`, `#6`, `#7`, and `#9` stay open, and Issue `#9` defers full-stream inputs | Build project-owned capture, v3 cache, probe, DSpark, and evaluator modules while amending Issues `#4` through `#9` |

- Uncommitted drafts for Issue `#4` sit in sibling worktree `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract` (commit `0120409b5003a187ac760391345a630fcf1fdc5a`), and the main checkout holds untracked stream reports that must be reconciled before execution.
- Stage 3 can rank all 8 arms cleanly without serving rollback by running offline held-out cache evaluation first, which decouples drafter comparison from Stage 4 serving work.

## Experiment flow

The recommended pipeline runs two-tier caching behind hard technical qualification gates so that stack defects, indexing errors, or state-rollback bugs cannot corrupt multi-GPU runs.

```mermaid
flowchart TD
    G0["Gate 0: Lock GPU image, alias fix, raw B45 parity, Volume v2"]
    S1A["Stage 1a: Sequential turn regeneration on 4xH200\nT=1.0, top_p=0.95, max effort, exact token IDs"]
    S1B_A["Stage 1b Tier A: Broad 4-stream capture on 4xB200\n500k screening positions, 12 or 15 depths, v3 named-slot cache"]
    S2["Stage 2: 8-horizon anchor-conditioned TVD probes on 1xH100\nGreedy 3-5 width-unit selection + parallel ELSI diagnostic"]
    S1B_B["Stage 1b Tier B: Compact shortlist capture on 4xB200\n16-18 vectors on 10M positions, reusing Tier A records"]
    S3["Stage 3: 5-layer reduced-exposure drafters on 1xH100 or 1xH200\nUp to 8 matched arms, 2.54 GB frozen target slice, offline tau_tilde rank"]
    G4["Gate 4a: vLLM rollback correctness qualification\nA=0..8, KDA/conv/16-slot tail, mod 4, over 2048 context, stops, T=1.0 top_p=0.95"]
    S4["Stage 4: End-to-end interleaved speedup benchmark on 4xH200\nTop 2 arms vs target-only and MTP across code, chat, long-context + 4-step attribution"]

    G0 --> S1A
    S1A --> S1B_A
    S1B_A --> S2
    S2 --> S1B_B
    S1B_B --> S3
    S3 --> G4
    G4 --> S4
```

## 1. Architecture, indexing, and candidate manifest

Source inspection of pinned `zai-org/GLM-5.3-Flash` (`glm5_next`, revision `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`) defines the exact layer layout, stream semantics, and capture hooks needed to map every candidate arm unambiguously.

### Pinned target constants and canonical indexing

- Decoder stack: `45` layers indexed `0..44`, hidden width `H = 4096`, vocabulary `V = 154880`, and `hc_mult = 4` residual streams (`reference/glm-5.3-flash/config.json:14-26,79-259`, `reference/transformers/src/transformers/models/glm5_next/configuration_glm5_next.py:57-62`, `reference/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py:299-336,1282-1511`).
- FFN schedule: dense FFNs at decoders `0, 1, 2` and MoE FFNs at decoders `3..44` (`288` routed experts, `8` selected per token, `1` shared expert).
- Attention schedule: `34` KDA layers (`64` heads, head dimension `128`, conv kernel `4`) and `11` DSA layers (MLA plus compressed-pool indexer with `top_k = 2048` and `pool_size = 4`) at decoders `3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43`. Final decoder `44` is MoE KDA.
- Native MTP metadata: `num_nextn_predict_layers = 1` (`reference/glm-5.3-flash/config.json:242`). The checkpoint stores layer-45 weights (`reference/glm-5.3-flash/model.safetensors.index.json:8-24`), and Transformers ignores layer 45 (`reference/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py:1379,1435-1437`).
- Boundary names (`docs/research/first-drafter-recommendation.md:147-167`): `B_k` is the raw four-stream state after completing decoder `k-1`, `M_k` is its unweighted mean across stream dimension `2`, and `R45` is `norm(M45)`. Raw means no extra target-final RMSNorm.

### Canonical 8-arm candidate manifest

The table below assumes 0-based decoder outputs for custom sets E, F, and G (`K` = KDA, `S` = DSA, MoE unless marked Dense).

| Arm | Description | 0-based decoders | Canonical features | Layer mix | Vectors / width | Normalization |
| --- | --- | --- | --- | --- | --- | --- |
| H | Approved Issue #3 control | `19, 27, 31, 35, 39, 43` | `[M20, M28, M32, M36, M40, M44]` | `6x S` / MoE | `6` / `24,576` | Raw means |
| A | Last three averaged | `42, 43, 44` | `[M43, M44, M45]` | `K, S, K` / MoE | `3` / `12,288` | Raw means |
| B | Even spread averaged | `8, 17, 26, 35, 44` | `[M9, M18, M27, M36, M45]` | `K, K, K, S, K` / MoE | `5` / `20,480` | Raw means |
| C | Probe-selected (Stage 2) | TBD in Stage 2 | 3-5 width units | TBD | `3-5` / `12,288-20,480` | Match arm rule |
| D | Final streams + early S0 | `44` + `29` (default) | `[B45.S0, B45.S1, B45.S2, B45.S3, B30.S0]` | `K, K` / MoE | `5` / `20,480` | Raw streams |
| E | Custom `2 41 42 43` | `2, 41, 42, 43` | `[M3, M42, M43, M44]` | `K/Dense + K, K, S/MoE` | `4` / `16,384` | Raw means |
| F | Custom `2 3 41 42 43` | `2, 3, 41, 42, 43` | `[M3, M4, M42, M43, M44]` | `K/Dense + S, K, K, S/MoE` | `5` / `20,480` | Raw means |
| G | Custom `41 42 43` | `41, 42, 43` | `[M42, M43, M44]` | `K, K, S` / MoE | `3` / `12,288` | Raw means |

- Candidate C stays within `12,288-20,480` width only if each selected unit is one mean or one stream. Picking three `concat4` entries yields `12` vectors (`49,152` width).
- Boundary-index sensitivity for E, F, and G: if `2 41 42 43`, `2 3 41 42 43`, and `41 42 43` refer to `B_k`/`M_k` rather than 0-based decoders, they shift to decoders `{1, 40, 41, 42}`, `{1, 2, 40, 41, 42}`, and `{40, 41, 42}`, which are all KDA layers with zero DSA layers. Under both conventions, E, F, and G omit final decoder `44` (`B45`/`M45`).
- Candidate D early-layer reconciliation: `B30.S0` (output of decoder `29`, MoE KDA, entering layer 30) is the recommended default because `docs/research/glm-5.3-flash-residual-streams-report.md:79-88,103-111` reports `68-98%` FFN contribution from layers `2-11`, `0.89-1.00` cosine with entering layer `13`, and single-token norm `5.7` versus `18.7/14.6/13.9`. Nearby `B31.S0` (after decoder `30`, MoE KDA) receives `30%` of layer-30 attention output share while reading `2%` from S0, and `B32.S0` (after decoder `31`, MoE DSA) reads `60%` from S0 and directs `6%` to S0 (`docs/research/glm-5.3-flash-stream-usage-by-layer.md:134-139`).

### Capture depth union, raw hook mechanics, dispatch defect, and report limits

- Depth-union arithmetic (derived from the manifest): the 11-depth core covering A, B, D at `B30`, and 0-based E/F/G uses decoders `{2, 3, 8, 17, 26, 29, 35, 41, 42, 43, 44}` (`B{3, 4, 9, 18, 27, 30, 36, 42, 43, 44, 45}`). Adding decoder `31` (`B32`) reaches 12 depths and covers control depths `31, 35, 43`, but still misses control-only decoders `19, 27, 39` (`M20, M28, M40`). Full 8-arm four-stream coverage requires 15 depths (`{2, 3, 8, 17, 19, 26, 27, 29, 31, 35, 39, 41, 42, 43, 44}`), or 12 full-stream depths plus 3 mean-only slots (`M20, M28, M40`). Adding `B13` (decoder `12`) or `B31` (decoder `30`) adds 1 depth each.
- Raw layer-44 capture hook: `output_hidden_states=True` overwrites `hidden_states[45]` with collapsed, final-RMSNormed `last_hidden_state` `[B, T, 4096]` (`reference/transformers/src/transformers/utils/output_capturing.py:115-136,234-246,292-305`), erasing raw `B45`. Capture must attach direct forward hooks to `model.model.language_model.layers[i]` and extract `output[0]` from `(hidden_streams, topk_indices)` (`reference/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py:1345-1349,1434-1440,1494-1511,1888-1891,2147-2150`). Gate 0 must pass the exact parity test `text.norm(raw_B45.mean(dim=2)) == last_hidden_state` in the captured dtype matching `hc_head` (`reference/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py:74-79,332-336`).
- Pinned `deepseek_sparse_attention` defect (source-predicted, unexecuted): `reference/glm-5.3-flash/config.json:79-124` lists `"deepseek_sparse_attention"`, while `reference/transformers/src/transformers/models/glm5_next/configuration_glm5_next.py:164-172` converts only `"full_attention"` to `"indexed_attention"`. Dispatch lookups in `reference/transformers/src/transformers/cache_utils.py:1375-1405,1967-1974` and `reference/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py:1461-1500,2363` accept only `"indexed_attention"` and `"linear_attention"`, predicting `KeyError: 'deepseek_sparse_attention'` unless `text_config.layer_types` is normalized in memory before model construction (keeping pinned files byte-identical).
- Evidence limit of the 11-token stream reports: `docs/research/glm-5.3-flash-residual-streams-report.md:59-88,103-111,200-249` ran FP32 CPU dequantized inference on 2 factual English prompts (`11` word tokens, `7-8` tokens per sequence), with no logit-parity test, no code, reasoning, long-context, or image prompts, and no scripts or traces. Because DSA retains `2048 / 4 = 512` four-token pools plus up to `3` tail tokens (`reference/glm-5.3-flash/config.json:22-26`, `reference/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py:883-906`), 7-8 token prompts never trigger competitive sparsification. Treat S0 mean shares (`4-12%` at layers `30-40`) and late cosines (`0.93` for `42/43` and `0.65` for `43/44`) as hypotheses to test in Stages 2 and 3.

## 2. Dataset, two-tier cache, and storage arithmetic

Exact BF16 byte arithmetic shows that storing four streams across 12-15 depths scales to multiple TiB at training scale, making a two-tier cache and a v3 named-slot format mandatory.

### Approved Issue #4 controls and uncommitted worktree state

- Approved controls 1-28 ([Issue #4 approval comment](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6436010406)): OpenPerfectBlend (`af60f3c...`), English-first, pilot mixture `40%` code, `30%` maths, `20%` other STEM, and `10%` chat-instructions counted by retained assistant-response examples.
- Regeneration and split rules: regenerate one conversation version sequentially from regenerated history at `temperature=1.0`, `top_p=0.95`, max effort, and `clear_thinking=false`. Each training record owns one current assistant response plus its exact preceding prefix, using an `80/10/10` prompt-family split (seed `42`) with an untouched final test set.
- Authoritative token provenance and durability: record exact unpadded engine prompt and completion token IDs, raw requests and outputs, stream semantics, and terminal evidence (parsed-text retokenization is not an authoritative fallback). Persist admission reservations before decoding, completed turns before successors, counters, retry counts, and the original deadline.
- Generation pilot ceilings: `65,536` input tokens, `32,768` output tokens per attempt, `50` attempts including at most `2` retries, `500,000` accounted output tokens, and a 2-hour absolute deadline.
- Open Issue #4 items: training volume, max sequence length cap, storage limits, historical-data treatment, artifact access/publication, and full-contract sign-off. Uncommitted drafts live in `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract` (commit `0120409b5003a187ac760391345a630fcf1fdc5a`).

### Exact BF16 feature storage arithmetic

One BF16 hidden vector costs `4096 * 2 = 8,192 B` per token (`docs/target-contract.md:20-28`). Totals below cover feature payloads only and exclude `6 B/tok` for int32 `input_ids`, uint8 `attention_mask`, and uint8 `loss_mask`, plus `56 B/sample` index metadata (`<QIIQQQQQ`, `upstream/deepspec/deepspec/data/target_cache_dataset.py:20-26,57-97`).

| Feature layout | Vectors | B/tok | 500k tok | 2M tok | 10M tok | 100M tok |
| --- | --- | --- | --- | --- | --- | --- |
| 10 depths x 4 streams + teacher | 41 | `335,872` | `156.40 GiB` | `625.61 GiB` | `3.05 TiB` | `30.55 TiB` |
| 12 depths x 4 streams + teacher (7x control) | 49 | `401,408` | `186.92 GiB` | `747.68 GiB` | `3.65 TiB` | `36.51 TiB` |
| 14 depths x 4 streams + teacher | 57 | `466,944` | `217.44 GiB` | `869.75 GiB` | `4.25 TiB` | `42.47 TiB` |
| 15 depths x 4 streams + teacher (full union) | 61 | `499,712` | `232.70 GiB` | `930.79 GiB` | `4.54 TiB` | `45.45 TiB` |
| 45 raw means + teacher (Issue #9) | 46 | `376,832` | `175.48 GiB` | `701.90 GiB` | `3.43 TiB` | `34.27 TiB` |
| Shortlist union (10-12 means + 4 final + S0 + teacher) | 16-18 | `131,072-147,456` | `61.04-68.67 GiB` | `244.14-274.66 GiB` | `1.19-1.34 TiB` | `11.92-13.41 TiB` |
| Approved 6-mean control + teacher | 7 | `57,344` | `26.70 GiB` | `106.81 GiB` | `534.06 GiB (0.52 TiB)` | `5.22 TiB` |

- Intermediate scale points for 41, 49, and 57 vectors reach `1,564.03 GiB`, `1,869.20 GiB`, and `2,174.38 GiB` at `5M` tokens, and `15.27 TiB`, `18.25 TiB`, and `21.23 TiB` at `50M` tokens.
- Pilot prefix-position ceiling: `50 * 65,536 + 500,000 = 3,776,800` conservative full-record positions take `1,411.92 GiB` at 49 vectors and `1,757.70 GiB` at 61 vectors, compared with `201.70 GiB` at 7 vectors (`/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/handoffs/dataset-training-contract.md:279-302`, `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/research/configuration-pilot-plan.md:224-228`, `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/research/drafter-data-scaling.md:245-248`). Response-only capture is invalid because draft anchors attend to `a-2048 <= t < a`, and target recurrent/DSA states must run over the complete conversation prefix rather than a 2048-token suffix.
- Per-record RAM, VRAM, and shard spikes (`upstream/deepspec/scripts/data/prepare_target_cache.py:98,122-129,149-150,274-278`, `upstream/deepspec/deepspec/data/target_cache_dataset.py:226-228,341-359,410-487,615-695,744-870`): a single 49-vector record takes `3.06 GiB` at `8,192` tokens, `6.13 GiB` at `16,384`, `12.25 GiB` at `32,768`, `24.50 GiB` at `65,536`, and `36.75 GiB` at `98,304`. A `64 GiB` shard fits only `20`, `10`, `5`, `2`, or `1` complete samples at those lengths. Upstream `prepare_target_cache.py` holds all hook outputs live across `torch.cat` (about `2x` VRAM), defaults to `batch_size=32`, and queues `128` byte records (`3,136 GiB` RAM at `65,536` tokens). Upstream reading keeps `4` mmaps open and `.copy()`s all stored columns even when an arm uses fewer features.
- Two-tier cache savings (`/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/research/configuration-pilot-plan.md:199-210`): Tier A captures broad 4-stream features on `500k` screening positions, and Tier B captures only the `16-18` vector shortlist union on `10M` training positions. This cuts storage by `51.1-62.4%`, or `53.3-64.0%` when Tier B reuses Tier A records (narrowing `49` vectors to `16` drops `3,738.4 GiB` to `1,407.6 GiB`, saving `62.35%`, or `1,346.6 GiB` and `63.98%` with reuse).

### Exact `upstream/deepspec` gaps and v3 named-slot cache design

- Generation and parser (`upstream/deepspec/scripts/data/generate_train_data.py:20-35,70-158,279-316`, `upstream/deepspec/deepspec/data/parser.py:30-51,96-218`): add `reasoning_effort=max`, `clear_thinking=false`, durable per-turn journaling/resume, exact unpadded engine prompt/completion IDs, and current-turn ownership. Because `reference/glm-5.3-flash/chat_template.jinja:140-155,255-257` strips whitespace and inserts `<think>`, and `reference/glm-5.3-flash/tokenizer_config.json:5,29-30` sets `PAD = EOS`, unpadding must rely on recorded sequence length rather than token equality.
- Capture writer (`upstream/deepspec/scripts/data/prepare_target_cache.py:55-134,266-278`): inspect `.language_model.layers` and `text_config.hidden_size`, keep `[B, S, 4, 4096]` without cross-stream flattening, hook decoder `44` for raw `M45` instead of post-norm `last_hidden_state`, add byte-budgeted batches and bounded queues, and collate exact engine IDs.
- v3 named-slot cache schema (`upstream/deepspec/deepspec/data/target_cache_dataset.py:132-218,615-870`): upstream v2 forces exact `target_layer_ids` equality and flat `[S, L*H]` slices. Replace it with a project-owned v3 manifest carrying `slot_id`, `completed_boundary_depth`, `decoder_layer_index`, `stream_mode`, `normalization`, and `capture_configuration`, writing slot-major `[F, T, H]` chunks and slicing an ordered `feature_view` before collation and pinning.

## 3. Stage 2: probe screening, TVD, and greedy selection

Probing must match the anchor-conditioned 8-proposal layout of DSpark, account for parameter asymmetry across stream formats, and budget for full-vocabulary head backprop.

### Anchor alignment, probe architecture, and fairness

- Exact 8-proposal alignment (`upstream/deepspec/deepspec/modeling/dspark/common.py:86-96,251-294`, `upstream/deepspec/deepspec/modeling/dspark/qwen3/modeling.py:432-465`, `docs/research/first-drafter-recommendation.md:158-171`, `docs/research/context-feature-selection-questions.md:144-159,272-279`): DSpark row `j` at position `a+j` sees context `t < a`, receives `x_a` at `j=0` and mask tokens for `j>=1`, matches teacher state at `a+j`, and predicts `p_{a+j+1}` across 8 approved horizons (`p_{a+1}..p_{a+8}`). Public Qwen uses `block_size=7` (`upstream/deepspec/config/dspark/dspark_qwen3_8b.py:10-29`). An unconditioned probe `f_t -> (p_{t+1}..p_{t+7})` predicts the already-known anchor `x_a` at step `0`, structurally favoring `M45`.
- Recommended primary probe: condition on `(f_{a-1}, embed(x_a))` to predict `(p_{a+1}..p_{a+8})` through a shared rank-256 bottleneck `u = A_S f_S + C e(x_a)`, 8 horizon decoders `z_j = B_j u + b_j`, copied frozen target final RMSNorm `N_T` applied once, and copied frozen `lm_head`. Apply input normalization uniformly across all candidates (never on one arm alone). Because a single-position probe omits 2048-token K/V attention and the sequential Markov head, keep diverse arms in Stage 3.

| Probe head form | Single vector (`D = 4096`, 1 width unit) | `concat4` (`D = 16,384`, 4 width units) | Fairness impact |
| --- | --- | --- | --- |
| Eight full linear maps (`D -> 4096`) | `134.2M` weights | `536.9M` weights | `4.0x` capacity advantage for `concat4` |
| Shared `r = 256` bottleneck + 8 decoders | `10.49M` weights | `13.63M` weights | Narrows gap to `1.30x`, still report width units, parameter count, and rank sensitivity |

### TVD loss, `S_tau` ranking, full-vocab compute, and greedy protocol

- Objective and gradient stability (`upstream/deepspec/deepspec/modeling/dspark/loss.py:25-87,156-252`, `docs/research/first-drafter-recommendation.md:200-220`, [DSpark paper §3](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS1)): true TV is `0.5 * sum_v |p_v - q_v|` (upstream computes full L1 = `2 * TV` and divides by weight sum). Train with the approved `0.1 * CE(teacher_argmax) + 0.9 * true_TV` loss, `exp(-j/4)` horizon weights, and valid-count denominator. Pure TV gradients equal `0.5 * q_k * (s_k - sum_i q_i s_i)`, stalling when `q_k` is near `0`.
- `S_tau` vs mean-TV counterexample: rank candidates by per-anchor cumulative acceptance proxy `S_tau = 1 + sum_{i=0..7} prod_{j=0..i} (1 - TV_j)`, computing products inside each anchor before averaging. On two horizons, `(0.90, 0.50)` has worse mean TV (`0.300` vs `0.275`) than `(0.65, 0.80)`, yet higher `S_tau` (`2.350` vs `2.170`). `1 - TV` is exact one-step stochastic overlap, while the multi-step product is a teacher-forced proxy rather than deployed stochastic prefix expectation.
- Full-vocab head cost and chunking (arithmetic derivation, unexecuted, `docs/target-contract.md:20-24`, `upstream/deepspec/deepspec/modeling/dspark/loss.py:60-87`): frozen `lm_head` (`634,388,480` weights, `1.182 GiB` BF16) still needs input-gradient backward passes. For `100k` anchors across 8 horizons, head forward plus backward takes `2.030 PFLOP/fit`. Five greedy rounds over 60 candidates (`290 fits`) take `588.7 PFLOP`, and 72 candidates (`350 fits`) take `710.5 PFLOP` (`1.64-1.97` hours at a hypothetical sustained `100 TFLOP/s`, excluding probe layers, teacher reconstruction, softmax/TV, validation, and I/O). FP32 logits `[8, 154880]` take `4.73 MiB/anchor` (`2.36 GiB` at batch `512`), requiring chunked head evaluation. Top-K teacher truncation satisfies `|TV(p, q) - TV(p_tilde, q)| <= eps_tail` and does not eliminate full-vocab student softmax, so use top-K only for coarse prescreening and rescore all finalists with exact full-vocab TV.
- Greedy width-unit selection and Issue #9 reconciliation (`/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/research/elsi-evaluation-review.md:8-17,168-190,266-310`, `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/research/configuration-pilot-plan.md:171-210,331-343`): budget 3-5 width units (`1` mean or `1` stream = `1` unit, and `concat4` = `4` units) and block algebraically redundant additions (do not add a mean when all 4 streams of that layer are already selected). Use grouped prompt-family splits stratified by domain and prefix length (`<=2048` vs `>2048`), score an anchor-only baseline plus control H, run singleton screening, conditional greedy refits, and bounded 1-for-1 swaps, stop when paired prompt-family bootstrap lower confidence bound falls below a predeclared practical threshold, and run at least 3 seeds on finalists. Amend Issue `#9` to preserve the 6-mean control and 6/7-feature comparison, add this 8-horizon TV probe and 3-5 width-unit stream track, keep ELSI and ELSI-C as non-gating parallel diagnostics (prior review found modest, model-dependent gains and no speedup evidence), and deduplicate the shortlist.

## 4. Stage 3: small drafters, DSpark port, and acceptance metrics

Training the approved 5-layer width-4096 drafter under reduced, matched exposure avoids depth bias against early features and lets an offline held-out evaluator rank all 8 arms before Stage 4 serving begins.

### Backbone sizing and exact parameter counts

- Keep the approved 5-layer width-4096 backbone at reduced training exposure (`/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/research/configuration-pilot-plan.md:81-86,261-266`). Narrowing hidden width breaks the shape match with frozen `embed_tokens` and `lm_head` (`upstream/deepspec/deepspec/modeling/dspark/qwen3/modeling.py:270-281`), and shrinking to 2-3 layers biases against early layers (`2, 3, B30.S0`) that need deeper transformation.
- Frozen parameter floor is `1,268,781,056` (`embed_tokens` + `lm_head` + `teacher_norm`, unchanged across depths). Trainable parameters equal `218,112,128 * d + 16,777,216 * n + 79,311,105`, including the rank-256 Markov head (`2 * V * r = 79,298,560`, `upstream/deepspec/deepspec/modeling/dspark/markov_head.py:17-18`).

| Draft layers `d` | Frozen floor | Trainable `n = 3` | Trainable `n = 4` | Trainable `n = 5` | Trainable `n = 6` |
| --- | --- | --- | --- | --- | --- |
| `d = 2` (proxy risk) | `1,268.8M` | `565.9M` | `582.6M` | `599.4M` | `616.2M` |
| `d = 3` (proxy risk) | `1,268.8M` | `784.0M` | `800.8M` | `817.5M` | `834.3M` |
| `d = 5` (approved) | `1,268.8M` | `1,220.2M` | `1,237.0M` | `1,253.8M` | `1,270.5M` |

### Project-owned `glm5_next` DSpark port, scaling hazard, and matched controls

Keep `upstream/deepspec/` frozen for reference and implement the `glm5_next` drafter port inside project-owned modules.

| Component | Upstream reference | Required project-owned change |
| --- | --- | --- |
| Draft model (`modeling/dspark/glm5_next/{config,features,modeling}.py`) | `upstream/deepspec/deepspec/modeling/dspark/qwen3/modeling.py:48-79,154-198,240-267,448-465` | Use Qwen3-style dense layers with full-head RoPE (`theta=10000`), avoid Gemma4 `scale=1`/softcap/V-norm (`upstream/deepspec/deepspec/modeling/dspark/gemma4/modeling.py:40-80,109-128`) and GLM NoPE (`reference/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py:1497-1504`), size `fc.in_features = n * 4096`, and apply copied frozen `teacher_norm` once to raw `M45` |
| Synthetic block attention mask | `upstream/deepspec/deepspec/modeling/dspark/common.py:78-106` | Enforce same-document sliding window `a-2048 <= t < a` (upstream currently exposes all `t < a` without document boundaries) |
| Loss and microbatch accumulation | `upstream/deepspec/deepspec/modeling/dspark/loss.py:73-87,152-163,227-252`, `upstream/deepspec/deepspec/trainer/base_trainer.py:373-380` | Use true half-L1 TV, approved `0.1 / 0.9 / 1.0` weights, valid-count denominator, and numerator/count aggregation across microbatches and ranks |
| Trainer, checkpoints, and evaluator | `upstream/deepspec/deepspec/trainer/base_trainer.py:175-282`, `upstream/deepspec/deepspec/trainer/ckpt_manager.py:64-81,195-219`, `upstream/deepspec/deepspec/trainer/dspark_trainer.py:1-48` | Replace full `328 GB` CPU target load with selective `2.54 GB` BF16 load, refreeze `teacher_norm` on resume, save feature/exposure/anchor-RNG metadata, isolate arm directories, and build a standalone held-out cache evaluator (missing upstream) |

- Per-slot scaling hazard before `fc`: upstream normalizes only after `fc(concat)` (`upstream/deepspec/deepspec/modeling/dspark/qwen3/modeling.py:240-245,373`), while `B30.S0` norm differs sharply from final streams (`docs/research/glm-5.3-flash-residual-streams-report.md:79-88,200-216`). Keep raw inputs across all 8 arms in the primary run so control H stays identical to Issue #3, and log per-slot contribution and gradient norms. If running an optional normalized comparison, apply uniform nonlearned per-slot RMSNorm across all 8 arms, relabel H as a normalized control, never normalize Candidate D alone, and use `norm(mean(streams))` for averaged layers.
- Matched-control initialization (`/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/research/configuration-pilot-plan.md:192-196`, `upstream/deepspec/deepspec/modeling/dspark/qwen3/modeling.py:240-268`): save one canonical `base_init.pt` for all shape-invariant trainable modules and load it before optimizer creation and sharding. Seed each `H x H` block of `fc` by feature key so shared features start identically across arms, make sure that hashes match bitwise, and reset training and anchor RNGs afterward. Existing `token_budget_batcher.py` served cache preparation rather than trainer batching (`docs/research/glm5-salvage-assessment.md:69-84`).

### Decoupling Stage 3 offline screening from Stage 4 online metrics

- Stage 3 cache-only held-out evaluation (no KDA rollback needed): report per-position `TV_j`, `a_j = 1 - TV_j`, per-block survival `S_tilde_k = prod_{j<k} a_j`, `E_tilde[L] = sum_{k=1..8} S_tilde_k`, and `tau_tilde = 1 + E_tilde[L]` across common fully eligible 8-position blocks (plus a censored-block diagnostic) with paired per-conversation uncertainty (`upstream/deepspec/deepspec/modeling/dspark/loss.py:40-70,192-204`).
- Stage 4 online denominator fix (`upstream/deepspec/deepspec/eval/base_evaluator.py:407-440,491-502,585-598`): upstream `accepted_at_pos[j] / proposals_at_pos[j]` computes marginal survival `P(L > j | D > j)`, not conditional acceptance `P(L > j | D > j, L >= j)`. Report both curves, and separate draft-only accepted tokens from actual stop-aware committed progress.

## 5. Stage 4: hybrid state rollback, serving runtime, and speedup benchmark

End-to-end speedup requires exact rollback across 34 recurrent KDA layers and 11 sparse DSA layers, making vLLM the primary Stage 4 serving engine behind a strict correctness gate.

### Exact mutable state anatomy and rollback mechanics

- Pinned Transformers state per batch item at committed prefix `N` (`reference/glm-5.3-flash/config.json:8,21-26,78,126-179,245-248`, `reference/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py:474-513,632-763,834-1009,1190-1199`, `reference/transformers/src/transformers/cache_utils.py:163-180,324-385,1106-1245`):
  - `34` KDA layers: FP32 recurrent `[64, 128, 128]` (`4,194,304 B`) plus BF16 merged QKV conv `[24576, 4]` (`196,608 B`) = `149,291,008 B` (`142.375 MiB`) constant.
  - `11` DSA layers: BF16 MLA latent `[1, N, 512]` (`1,024 * N` B) plus BF16 packed raw indexer `[N, 257]` (`514 * N` B) = `16,918 * N` B.
  - Total per request: `149,291,008 + 16,918 * N` B (`218.6 MB` at `4,096`, `426.5 MB` at `16,384`, `703.7 MB` at `32,768`).
- Inspected vLLM serving differences: KDA conv width is `3 + K` (`11` for `K = 8`) with multi-slot recurrent buffers. Compressed indexer pools store `132 B` per 4-token pool (`128` FP8 bytes plus FP32 scale), and the raw indexer tail ring needs `4 * next_pow2(ceil((4 + K) / 4)) = 16` slots (`8,192 B` per layer), because a 4-slot ring corrupts boundary pools on rejection.
- Why Transformers `.crop()` fails: KDA recurrent state is non-croppable (`reference/transformers/src/transformers/cache_utils.py:1106-1151`), `DynamicLayer.crop()` rejects positive lengths (`reference/transformers/src/transformers/cache_utils.py:163-180`), and assisted generation rejects stateful models (`reference/transformers/src/transformers/generation/utils.py:1865-1876`).

### Ranked serving and verification paths

| Rank | Engine / path | Inspected capabilities | Remaining work and limits |
| --- | --- | --- | --- |
| 1 (Primary) | vLLM | Completed-mHC capture ([model.py](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/models/glm5next/common/model.py#L773-L856)), KDA/conv accepted-prefix recovery ([kda.py](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/models/glm5next/common/kda.py#L527-L688)), 16-slot speculative indexer tail ring ([attention.py](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/models/glm5next/common/attention.py#L125-L179), [regression test](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/tests/kernels/test_kpool_decode_update_batched.py#L388-L463)), native DSpark model and sequential Markov sampler ([qwen3_dspark.py](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/model_executor/models/qwen3_dspark.py#L192-L372), [speculator.py](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L116-L209)), official GLM recipe, publisher-reported public DSpark card | Pin build and export format, qualify custom taps/order/all `A = 0..8`/sampling, and add separate-stream export hooks only if Candidate D reaches top 2 (inspected hooks collapse streams to means) |
| 2 (Backup) | SGLang | Exact-target capture ([glm5_next.py](https://github.com/sgl-project/sglang/blob/961bcf481d184be65c2a2879e62faa3e9d2fdc65/python/sglang/srt/models/glm5_next.py#L1099-L1186)), DSpark recurrent-state commit ([dspark_worker_v2.py](https://github.com/sgl-project/sglang/blob/961bcf481d184be65c2a2879e62faa3e9d2fdc65/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L1095-L1164)), official DSpark blog and GLM cookbook (MTP, DFlash2, `--enable-linear-replayssm-spec`), ReplaySSM design | Exact GLM plus custom DSpark plus separate 4-stream export is not proven by the DFlash2 recipe. Do not maintain two serving ports at once |
| 3 (Oracle only) | Custom PyTorch / Transformers snapshot-replay | Snapshots 34 KDA states (`149.29 MB`, at least `597.16 MB` copy traffic on reject), truncates DSA, and replays `A + 1` consumed rows of 9 verify rows (`A = 0` replays the anchor, `upstream/deepspec/deepspec/eval/base_evaluator.py:205-223,411-425`, `upstream/deepspec/deepspec/eval/dspark/draft_ops.py:136-147`) | Correctness oracle only. Never report speed because Transformers expands MLA latents to dense SDPA/eager (`reference/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py:1156-1275`) |
| Comparator | Native MTP | `1` MTP layer (`reference/glm-5.3-flash/config.json:242`, about `7.43B` parameters), supported in vLLM and SGLang recipes | Include as an end-to-end speedup comparator alongside target-only |

### Mandatory correctness qualification gate and benchmark protocol

- Gate 4a correctness qualification (before any timing number counts): force every accepted length `A = 0..8` and accepted-stop termination across nontrivial prefills and repeated cycles. Make sure that all 34 FP32 KDA matrices, conv windows, 11 MLA caches, and compressed indexer pools/tails match sequential execution across every `prefix_length mod 4`, across `>2048`, `4K`, `16K`, and `32K` contexts and page boundaries, and with stop IDs `154820`, `154827`, and `154829` in anchor, accepted, rejected, and bonus slots. Pass exact greedy (`T = 0`) continuation and stochastic (`T = 1.0, top_p = 0.95`) verification using actual post-Markov post-filter `q` and residual `(p - q)+` (stock `upstream/deepspec/eval.py:30-45` lacks `top_p`), with adaptive verification lengths disabled initially (`docs/target-contract.md:45-58,82-85`, `docs/research/dspark-flash-feasibility.md:304-335`).
- End-to-end speedup benchmark: test Code (HumanEval, MBPP, LiveCodeBench, repo editing at `<=1K`, `1-4K`, `4-8K`), Chat (MT-Bench, Arena-Hard-v2, multi-turn at `<=1K`, `1-4K`, `4-8K`), and Long-context (real repo/doc QA and summarization at `4-8K`, `16-24K`, `32-48K`, optional `64K`, all above the 512-pool/2048-token DSA budget). Run at least `100` prompts per bucket, at least `5` interleaved rounds, concurrencies `1, 4, 16, 32`, and a separate prefix-reuse track. Compare target-only, top two finalists, native MTP, and optional public DSpark under natural acceptance only (never SGLang simulated acceptance).
- 4-step capture-overhead attribution: vLLM reconstructs deferred mHC state and can all-gather under sequence parallelism, SGLang alters two-batch overlap under DFlash capture, and 6-depth BF16 four-stream export transfers `196.6 KB/tok` vs `49.2 KB/tok` for means (`1.77 MB` vs `442 KB` per 9-row verify step). Measure: (1) target-only with no taps, (2) target-only with taps discarded, (3) feature projection and transport without drafting, and (4) full DSpark.

## 6. Infrastructure, GPU topologies, stack audit, salvage, and cost envelope

Exact 62-shard header inspection establishes the hard VRAM floor for full-target passes, separates single-GPU probe/drafter work from multi-GPU target passes, and flags a five-version Transformers mismatch that must be locked before capture begins.

### Exact 62-shard target footprint and stage-by-stage Modal GPU topology

HTTP range reads across all 62 safetensors headers at revision `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` (`reference/glm-5.3-flash/model.safetensors.index.json:1-7`, `reference/glm-5.3-flash/README.md:25`, `reference/glm-5.3-flash/config.json:290-300,1804-1808`) measure `321,323,031,390` exact parameters (`313.33B` base-language + `7.43B` MTP layer 45 + `563.6M` vision, with `17.38B` active base-language elements per token and `17.94B` with vision), versus the published rounded `320B / 18B` figures. Native mixed-FP8 tensor payloads occupy `328,326,771,576 B` = `328.33 GB` = `305.78 GiB` (`314.40B` FP8 + `6.93B` BF16 = `13.85 GB` + `19.48M` FP32 including `19.19M` scales, and `328.34 GB` including headers). Hypothetical all-BF16 non-scale weights equal `642.65 GB` (`598.51 GiB`).

Because Modal provides `B200 = 180 GB`, `H200 = 141 GB`, and `H100 = 80 GB` up to `8` GPUs per container ([Modal B200/H200 guide](https://modal.com/blog/introducing-b200-h200), [Modal GPU docs](https://modal.com/docs/guide/gpu)), `1xB200` (`180 GB`) and `2xH200` (`282 GB`) cannot hold the `305.78 GiB` native FP8 checkpoint, and `4xH100` (`320 GB`) leaves almost no activation headroom (requiring `8xH100` on Hopper-80GB).

| Stage | Recommended Modal GPU | Rationale (source-inspected and derived) |
| --- | --- | --- |
| Stage 1a (regeneration) | `4xH200` first (`8xH200` default recipe) | Matches official vLLM 16K recipe ([vLLM GLM-5.3-Flash recipe](https://recipes.vllm.ai/zai-org/GLM-5.3-Flash)). `2xB200` fits tight short-context trials only |
| Stage 1b (4-stream capture) | `4xB200` first | Provides `720 GB` VRAM for `305.78 GiB` weights plus long-context hook buffers (`4xH200` only if measured memory fits) |
| Stage 2 (probes + TVD) | `1xH100` | No full target loaded. Selective BF16 `lm_head` is `1.27 GB`, and chunked FP32 `[4096, 154880]` takes `2.36 GiB` |
| Stage 3 (small drafters) | `1xH100` or `1xH200` | Replace `upstream/deepspec/deepspec/trainer/base_trainer.py:251-281` full-target CPU load with selective `2.54 GB` BF16 load (`embed_tokens`, `lm_head`, `teacher_norm`). Escalate to B200/FSDP only if measured memory requires it |
| Stage 4 (serving benchmark) | `4xH200` (or `4xB200`) | Match target-only controls on `4xH200`. Move to `4xB200` if long-context or recovery buffers require extra VRAM |

### Stack conflict audit and Issue #6 salvage matrix

- Five-version Transformers conflict (`pyproject.toml:11-14`, `README.md:55-58`, `upstream/deepspec/requirements.txt:1-18`, `reference/glm-5.3-flash/config.json:289`, `UPSTREAMS.toml:25-36`, `docs/bootstrap-verification.md:44-67`, `docs/research/artifact-inventory.md:87-90`): DeepSpec pins `transformers 5.10.2` (Torch `2.9.1`, Triton `3.5.1`), target export lists `5.16.0`, historical checkpoints list `5.19.0`, pinned `reference/transformers` (`50e35cc`) is `5.21.0.dev0`, and the stream report cited `5.24.0.dev0`. Current vLLM serving requires `vLLM >= 0.29.0` nightly plus `FlashInfer >= 0.6.18`.
- Kernel dependencies (`reference/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py:408-516,1238-1270`): pinned Transformers uses optional `fla` hub kernels and `causal_conv1d` (with slow PyTorch fallbacks) and SDPA/eager for DSA without ordinary FlashAttention or FlashMLA imports. Lock a project-owned GPU image and run a live Gate-0 smoke test before spending on data capture.

| Artifact or helper (`docs/research/artifact-inventory.md:19-157`, `docs/research/dspark-flash-feasibility.md:124-216,354-360`, `docs/research/glm5-salvage-assessment.md:62-84,145-172,240-244`) | Disposition | Condition |
| --- | --- | --- |
| Modal target weights (`~328.37 GB`) | Reuse read-only | Make sure that revision `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` and shard hashes match |
| 698 conversations, 686-example cache, 6 step-20 checkpoints (`~401.42 GB`), historical ELSI captures, HF `dspark-proxy-run` (`~614.03 GB`, Qwen-only) | Quarantine (diagnostic-only) | Never mix into approved training, probing, or headline comparisons |
| `token_budget_batcher.py`, `generate_train_data_glm.py`, Modal save/export/recovery helpers | Port with fixes | Add exact-ID provenance, durability, byte budgets, and trainer batching |
| `hidden_states.py` implicit mean-folding | Replace | Replace with explicit v3 boundary and stream manifests |

### Modal pricing, Volume v2 rules, and stage-gated cost envelope

- Published Modal rates ([Modal pricing](https://modal.com/pricing)): H100 `$3.9492/hr`, H200 `$4.5396/hr`, B200 `$6.2496/hr`, L4 `$0.7992/hr` (`4xH200` `$18.1584/hr`, `2xB200` `$12.4992/hr`, `4xB200` `$24.9984/hr`, `8xH100` `$31.5936/hr`), CPU `$0.04716/core-hr`, RAM `$0.007992/GiB-hr`, Volume storage `$0.09/GiB-month`.
- Modal Volume v2 ([Modal Volumes docs](https://modal.com/docs/guide/volumes)): request v2 explicitly because v1 remains the default and caps at `500k` inodes. Volume v2 supports unlimited total files, `262,144` files per directory, `< 1 TiB` max file size, up to `2.5 GB/s` unguaranteed throughput, concurrent distinct-file writers, and explicit commit/reload after close. The historical listed `1,174.38 GiB` footprint costs about `$105.69/month` gross before allowances.
- Illustrative GPU-only sensitivity (planning variables, not runtime forecasts, because live throughput is unmeasured and the historical `895 tok/s` 7-mean capture on `4xB200` that passed `8K` and OOMed at `16K` is not a current-stack forecast): `1M` generation on `4xH200` (`$5.04-$50.44`), `1M` broad capture on `4xB200` (`$6.94-$34.72` plus `$28.15-$33.65/month` storage per `1M` broad positions), probes `4-12h` on `1xH100` (`$15.80-$47.39`), `7-8` drafter arms `2-8h` each on `1xH100` (`$55.29-$221.16` for 7 arms or `$63.19-$252.75` for 8 arms), and Stage 4 serving `4-12h` on `4xH200` (`$72.63-$217.90`), totaling roughly `$156-$600+` GPU-only before qualification runs, storage, CPU/RAM, retries, extra seeds, or volumes beyond `1M` tokens.
- Enforce seven spend gates: (1) live stack qualification, (2) 100k-position capture smoke, (3) probe timing preflight, (4) single-arm train/save/reload, (5) remaining 7 arms, (6) serving correctness gate, and (7) interleaved speedup benchmark.

## 7. Open decisions to lock before writing the plan

Locking these eleven choices resolves every remaining tracker dependency and design branch before writing the execution plan.

| # | Decision | Concrete choices | Recommended default |
| --- | --- | --- | --- |
| 1 | Indexing of `2 41 42 43`, `2 3 41 42 43`, `41 42 43` | 0-based decoders vs 1-based `B_k`/`M_k` vs appending decoder `44` | 0-based decoders (`[M3, M42, M43, M44]`, `[M3, M4, M42, M43, M44]`, `[M42, M43, M44]`), keeping decoder `44` covered by Arms A, B, and D |
| 2 | Exact Candidate D early-layer tap | `B30.S0` (decoder `29`) vs `B31.S0` (decoder `30`) vs `B32.S0` (decoder `31`) | `B30.S0` as Candidate D default, while including `B32` in the Stage 2 screening grid |
| 3 | Tier A capture depth grid | `12` full-stream depths vs `15` full-stream depths vs `12` full-stream + `3` control means | `15` full-stream depths (or `12` full-stream + `M20, M28, M40`) so all 8 arms share one Tier A cache |
| 4 | Stage 3 arm budget | All `8` arms (H, A-G) vs trimmed subset | Keep all `8` arms under matched reduced exposure |
| 5 | Stage 3 drafter architecture | Approved 5-layer width-4096 at reduced exposure vs 2-3-layer proxy | Approved 5-layer width-4096 at reduced exposure to avoid depth bias against early layers |
| 6 | Pre-`fc` feature normalization in Stage 3 | Raw inputs on all 8 arms vs paired raw + uniform per-slot RMSNorm sensitivity | Raw inputs across all 8 arms to preserve Issue #3 control H unchanged, plus per-slot contribution/gradient logs |
| 7 | Stage 2 probe protocol | 8 anchor-conditioned horizons (`S_tau`, `0.1 CE + 0.9 true TV`, `r = 256`) vs 7 unconditioned horizons | 8 anchor-conditioned horizons, 3-5 width-unit cap, paired bootstrap LCB stopping, exact full-vocab finalist scoring |
| 8 | Issue `#9` scope reconciliation | Broad 4-stream + TV probe + non-gating ELSI vs strict 45-mean ELSI | Amend Issue `#9` to keep control H and 6/7-feature comparison, add the 8-horizon TV stream track, and keep ELSI/ELSI-C diagnostic |
| 9 | Issue `#4` open data and storage caps | Two-tier (`500k` Tier A + `10M` Tier B on Volume v2) vs single-tier broad cache | Lock two-tier caching on Volume v2, set max sequence length and retention caps, and finalize drafts in worktree `4-dataset-training-contract` |
| 10 | Stage 4 runtime and Candidate D serving hook | vLLM primary vs SGLang primary | Commit to vLLM as the sole Stage 4 engine, keep Transformers snapshot/replay as a correctness oracle, and build separate-stream vLLM hooks only if Candidate D makes top 2 |
| 11 | GPU stack lock (Issue `#5`) and salvage (Issue `#6`) | Audited project GPU lock + read-only target weight reuse vs ad-hoc upgrades | Pin one GPU image resolving the 5-version Transformers conflict and in-memory alias fix, quarantine prior runs as diagnostic-only, and enforce the 7 spend gates |

## Conflicts, evidence limits, and gaps

Every analytical conflict found across the repository and research inputs is reconciled below, and all unexecuted runtime claims stay strictly separated from source inspection and arithmetic derivations.

- Reconciled Candidate D tap conflict: one draft stream analysis penciled in `B31.S0`, whereas direct inspection of `docs/research/glm-5.3-flash-residual-streams-report.md:103-111` identifies `B30.S0` (output of decoder `29`, entering layer `30`) as the measured quiet-band point. The recommended manifest locks `B30.S0` for Candidate D and keeps `B32` (and optionally `B31`) available in Stage 2 screening.
- Arm count and depth-union tensions: combining 4 named arms, 3 custom sets, and approved control H yields 8 arms and 15 full-stream depths, exceeding the 10-12 depth sketch unless control depths `19, 27, 39` are stored mean-only or H is excluded.
- Governance and worktree state: Issues `#4`, `#5`, `#6`, `#7`, and `#9` remain open, uncommitted Issue `#4` drafts sit in `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract`, and the main checkout holds untracked research files including `docs/research/glm-5.3-flash-residual-streams-report.md` without scripts or traces.
- Unexecuted runtime and empirical unknowns: `KeyError: 'deepseek_sparse_attention'` is source-predicted and unexecuted on GPU. Real Modal throughput, peak activation VRAM at `16K-64K` context under `vLLM >= 0.29.0`, `FlashInfer >= 0.6.18`, `fla`, and `causal_conv1d`, and separate-stream serving overhead (deferred mHC reconstruction and SP all-gather) are unmeasured. Whether early/mid stream taps (`B30.S0`, decoders `2` and `3`) help on long-context (`>2048` tokens with active DSA sparsification), code, and reasoning workloads remains empirically unproven because the prior CPU report inspected only 11 tokens. The exact correlation between Stage 2 single-position `S_tau`, Stage 3 offline `tau_tilde`, and Stage 4 stochastic acceptance at `T = 1.0, top_p = 0.95` is also unmeasured.

## Sources

All file paths, line ranges, issue links, and URLs below come directly from the inspected evidence packet.

### Project repository files

- `README.md:55-58,82-88`
- `pyproject.toml:11-14,133-135`
- `UPSTREAMS.toml:25-36`
- `docs/target-contract.md:20-28,45-58,82-85`
- `docs/bootstrap-verification.md:44-67`
- `docs/research/first-drafter-recommendation.md:147-171,200-220`
- `docs/research/context-feature-selection-questions.md:144-159,272-279`
- `docs/research/glm-5.3-flash-architecture.md`
- `docs/research/glm-5.3-flash-residual-streams-report.md:59-88,103-111,200-249`
- `docs/research/glm-5.3-flash-stream-usage-by-layer.md:134-139`
- `docs/research/project-status.md`
- `docs/research/artifact-inventory.md:19-157`
- `docs/research/dspark-flash-feasibility.md:124-216,304-335,354-360`
- `docs/research/glm5-salvage-assessment.md:62-84,145-172,240-244`

### Uncommitted sibling worktree files (commit `0120409b5003a187ac760391345a630fcf1fdc5a`)

- `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/handoffs/dataset-training-contract.md:279-302`
- `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/research/token-record-and-recovery-contract.md`
- `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/research/configuration-pilot-plan.md:81-86,171-228,261-266,331-343`
- `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/research/drafter-data-scaling.md:245-248`
- `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract/docs/research/elsi-evaluation-review.md:8-17,168-190,266-310`

### Pinned reference snapshots and upstream DeepSpec files

- `reference/glm-5.3-flash/README.md:25`
- `reference/glm-5.3-flash/config.json:8,14-26,78-259,289-300,1804-1808`
- `reference/glm-5.3-flash/model.safetensors.index.json:1-24`
- `reference/glm-5.3-flash/chat_template.jinja:140-155,255-257`
- `reference/glm-5.3-flash/tokenizer_config.json:5,29-30`
- `reference/transformers/src/transformers/models/glm5_next/configuration_glm5_next.py:57-62,164-172`
- `reference/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py:74-79,299-336,408-516,632-763,834-1009,1156-1275,1282-1511,1888-1891,2147-2150,2363`
- `reference/transformers/src/transformers/cache_utils.py:163-180,324-385,1106-1245,1375-1405,1967-1974`
- `reference/transformers/src/transformers/utils/output_capturing.py:115-136,234-246,292-305`
- `reference/transformers/src/transformers/generation/utils.py:1865-1876`
- `upstream/deepspec/requirements.txt:1-18`
- `upstream/deepspec/config/dspark/dspark_qwen3_8b.py:10-29`
- `upstream/deepspec/scripts/data/generate_train_data.py:20-35,70-158,279-316`
- `upstream/deepspec/scripts/data/prepare_target_cache.py:55-134,149-150,266-278`
- `upstream/deepspec/deepspec/data/parser.py:30-51,96-218`
- `upstream/deepspec/deepspec/data/target_cache_dataset.py:20-26,57-97,132-228,341-359,410-487,615-695,744-870`
- `upstream/deepspec/deepspec/modeling/dspark/common.py:78-106,251-294`
- `upstream/deepspec/deepspec/modeling/dspark/loss.py:25-87,152-252`
- `upstream/deepspec/deepspec/modeling/dspark/markov_head.py:17-18`
- `upstream/deepspec/deepspec/modeling/dspark/qwen3/modeling.py:48-79,154-198,240-290,373,432-465`
- `upstream/deepspec/deepspec/modeling/dspark/gemma4/modeling.py:40-80,109-128`
- `upstream/deepspec/deepspec/trainer/base_trainer.py:175-282,373-380`
- `upstream/deepspec/deepspec/trainer/ckpt_manager.py:64-81,195-219`
- `upstream/deepspec/deepspec/trainer/dspark_trainer.py:1-48`
- `upstream/deepspec/deepspec/eval/base_evaluator.py:205-223,407-440,491-502,585-598`
- `upstream/deepspec/deepspec/eval/dspark/draft_ops.py:136-147`
- `upstream/deepspec/eval.py:30-45`

### GitHub tracker issues and pull requests

- [Issue #2: Wayfinder map](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/2)
- [Issue #3: First drafter recipe and feature contract](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/3)
- [Issue #3 authoritative resolution comment](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/3#issuecomment-6383354884)
- [PR #10: Approved baseline publication](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/pull/10)
- [Issue #4: First dataset and per-turn training contract](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4)
- [Issue #4 controls 27-28 approval comment](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6436010406)
- [Issue #5: Training stack and compute setup](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/5)
- [Issue #6: Prior code and artifacts](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/6)
- [Issue #7: First-run protocol and evidence](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/7)
- [Issue #9: Broad-capture and ELSI comparison protocol](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/9)

### External papers, model metadata, serving sources, and Modal docs

- [DSpark paper §3](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS1)
- [GLM-5.3-Flash Hugging Face metadata API (pinned revision)](https://huggingface.co/api/models/zai-org/GLM-5.3-Flash/revision/46a050bec13002ad29ee795c16e61cf4fa3c4a9c)
- Immutable shard header URL pattern: `https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/model-00001-of-00062.safetensors`
- [RedHatAI public GLM-5.3-Flash DSpark card](https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark/raw/main/README.md)
- [Pinned Transformers version file (`50e35cc`)](https://raw.githubusercontent.com/huggingface/transformers/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/__init__.py)
- [Official vLLM GLM-5.3-Flash recipe](https://recipes.vllm.ai/zai-org/GLM-5.3-Flash)
- [vLLM GLM-5-Next completed-mHC capture](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/models/glm5next/common/model.py#L773-L856)
- [vLLM KDA speculative recovery](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/models/glm5next/common/kda.py#L527-L688)
- [vLLM compressed indexer pools](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/models/glm5next/common/attention.py#L125-L179)
- [vLLM speculative indexer tail ring](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/models/glm5next/common/attention.py#L252-L277)
- [vLLM rejected-pool-tail regression test](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/tests/kernels/test_kpool_decode_update_batched.py#L388-L463)
- [vLLM native DSpark model](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/model_executor/models/qwen3_dspark.py#L192-L372)
- [vLLM sequential Markov proposal sampler](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L116-L209)
- [vLLM KDA state dtype shapes](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/model_executor/layers/mamba/mamba_utils.py#L133-L149)
- [vLLM KDA state allocation shapes](https://github.com/vllm-project/vllm/blob/49d634bd6a3dc7433d8fb464821c95c76db85350/vllm/model_executor/layers/mamba/mamba_utils.py#L296-L319)
- [SGLang GLM-5-Next capture hooks](https://github.com/sgl-project/sglang/blob/961bcf481d184be65c2a2879e62faa3e9d2fdc65/python/sglang/srt/models/glm5_next.py#L1099-L1186)
- [SGLang GLM-5-Next stream contraction](https://github.com/sgl-project/sglang/blob/961bcf481d184be65c2a2879e62faa3e9d2fdc65/python/sglang/srt/models/glm5_next.py#L1514-L1538)
- [SGLang DSpark recurrent-state commit](https://github.com/sgl-project/sglang/blob/961bcf481d184be65c2a2879e62faa3e9d2fdc65/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L1095-L1164)
- [LMSYS DSpark SGLang integration article](https://www.lmsys.org/blog/2026-07-06-dspark-sglang)
- [SGLang GLM-5.3-Flash cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/GLM/GLM-5.3-Flash)
- [NVIDIA ReplaySSM article](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding)
- [Modal pricing](https://modal.com/pricing)
- [Modal GPU guide](https://modal.com/docs/guide/gpu)
- [Modal Volumes guide](https://modal.com/docs/guide/volumes)
- [Modal B200 and H200 announcement](https://modal.com/blog/introducing-b200-h200)

## TL;DR

Lock the 11 open indexing, depth-grid, normalization, and tracker decisions first, then plan a two-tier, seven-gate pipeline that captures broad 4-stream features on 500k tokens for 8-horizon TVD probe screening, trains up to 8 matched 5-layer reduced-exposure drafters on a compact 10M-token shortlist cache using single GPUs, and benchmarks only the top two finalists on vLLM after passing full hybrid KDA/DSA rollback qualification.
