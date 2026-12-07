# Drafter data size, training exposure, and diminishing returns

Evidence reviewed on 2026-10-24 for the [dataset decision][decision].
No corpus size, cache layout, or training budget is approved by this review.
The [temperature/size clarification](training-data-temperature-and-size.md)
distinguishes the pilot from the full training total and data sampling from evaluation.

## Answer

There is no verified data-size threshold for this GLM drafter. Published curves
show diminishing returns in particular settings, usually gradually rather than
at one cutoff. Multiple datasets help when they add useful coverage; dataset
count itself is not the objective.

Recommend one resumable baseline run, evaluated against fixed validation
examples, with a separate final test kept untouched. Corpus selection, sample
count, and numeric budgets remain user decisions.

The approved target is GLM-5.3-Flash revision
`46a050bec13002ad29ee795c16e61cf4fa3c4a9c`. The fresh drafter has five dense layers,
bidirectional eight-proposal blocks, and six raw context features. Its fresh
mixed chat/math/code responses will use max effort and temperature zero.
[Approved model contract][contract]

## What counts as data?

- **Examples:** one conversation can contain several assistant turns. Duplicate
  conversations and related question variants do not provide independent coverage.
- **Completion tokens:** all retained reasoning and answer positions. Their lengths
  under the approved GLM settings remain unmeasured.
- **Captured positions:** input prefixes, formatting, and responses. Per-turn
  storage can repeat prefixes. These positions are not distinct vocabulary IDs
  or necessarily independent content.
- **Supervision occurrences:** valid prediction targets summed across training
  visits, selected anchors, and proposal offsets. Offset `j` uses state `a+j`
  to predict token `a+j+1`. Each anchor supplies at most eight valid targets;
  masks, overlap, and resampling change the actual count. [Anchor selection][training]

An epoch is one sampler-defined pass over the selected training sequences. It
need not expose every token exactly once, so raw tokens multiplied by epochs is
not an exact supervision total.

At comparable sequence lengths, a smaller corpus reduces generation, capture,
and storage work, but can miss domains, long responses, and uncommon cases.
Training work also falls if total exposure is smaller; training a smaller corpus
for the same number of steps need not cost less. More genuinely distinct data
can broaden coverage. Repeated passes increase optimization and coverage of
existing material without adding independent questions. No matched-cost GLM
evidence here establishes whether new examples beat additional passes.

## What the measured curves show

The acceptance-length figures below count progress per verification, including
a target-generated token. They are not draft-token acceptance probabilities.
Trees, proposal lengths, and counters also differ, so absolute values should not
be ranked across studies. [HASS counter][hass-counter] ·
[EAGLE counter][eagle-counter] · [DFlash definition][dflash-definition]

None provides an equal-compute sizing comparison for our GLM configuration.

### HASS: a corpus-size sweep

HASS Table 10 varies random fractions of 68,000 ShareGPT dialogues for
Llama-2-Chat-7B, evaluated at temperature zero, batch size one, with a 60-node,
depth-six tree. These are the exact published means across MT-Bench, HumanEval,
and GSM8K. Dialogue counts are arithmetic conversions of the fractions, not
verified retained or unique training counts. [HASS appendix][hass]

| Nominal dialogues | EAGLE-2 progress | EAGLE-2 speedup | HASS progress | HASS speedup |
| --- | --- | --- | --- | --- |
| 8,500 | 3.23 | 1.95× | 4.11 | 2.52× |
| 17,000 | 3.79 | 2.26× | 4.59 | 2.80× |
| 34,000 | 4.28 | 2.59× | 4.93 | 3.13× |
| 68,000 | 4.61 | 2.81× | 5.15 | 3.24× |

Successive HASS doublings add 0.48, 0.34, and 0.22 progress tokens. Returns
diminish, but the endpoint is still improving. The final doubling raises speedup
from 3.13× to 3.24× in that setup; doubling data does not double speed.

HASS at 17,000 nominal dialogues nearly matches EAGLE-2 at 68,000 in progress.
This demonstrates different use of data, not a guaranteed fourfold saving in
generation or compute.

Per-point steps, epochs, initialization, compute, and common subset/validation
manifests are undisclosed. The default sweep retains ShareGPT answers; target
regeneration is a separate experiment. Example training scripts do not establish
the checkpoint lineage of each table entry. The appendix's Llama-3/EAGLE-2 curve
has increasing increments, so diminishing gains are not universal even within
this paper.

### EAGLE-3: architecture changes the apparent plateau

Approximate readings from EAGLE-3 Figure 1 give:

| ShareGPT-relative data scale | EAGLE-2 progress | EAGLE-3 progress |
| --- | --- | --- |
| 1× | Approximately 4.05 | Approximately 5.21 |
| 2× | Approximately 4.15 | Approximately 5.59 |
| 4× | Approximately 4.17 | Approximately 5.91 |
| 8× | Approximately 4.19 | Approximately 6.13 |

EAGLE-2 is nearly flat beyond 2×. EAGLE-3 continues improving through 8×,
with smaller gains per doubling. These are plot-derived estimates, calibrated
from the published SVG, not exact numerical table entries.
[Figure 1][eagle] · [Acceptance-length plot][eagle-plot]

The target is Llama-3.1-8B-Instruct on MT-Bench; the figure caption does not specify
temperature. The paper's recipe describes approximately 68k ShareGPT entries,
but the scale points lack audited unique-question manifests. Do not convert 8×
into an exact number of independent questions. Per-point token/compute budgets
and training exposure are also undisclosed.

Tree depth changes between methods, so the between-method gap is not a data-only
comparison. Four points establish neither convergence nor a universal cutoff.

### DFlash: repeated passes can have diminishing returns

The DFlash MATH-500 epoch ablation gives these approximate plot readings for
its position-weighted loss:

| Epoch | Progress / acceptance length |
| --- | --- |
| 1 | Approximately 4.43 |
| 4 | Approximately 6.08 |
| 6 | Approximately 6.36 |
| 7 | Approximately 6.43 |
| 9 | Approximately 6.35 |

Here, loss decay weights later prediction positions less; it does not refer to
the learning-rate schedule. Epochs 1 to 4 gain approximately 1.65; epochs 4 to 7 gain 0.35;
epochs 6 to 7 gain only 0.07. The subsequent 0.08 decline has no error bars.
It does not establish epoch seven as statistically optimal or prove overfitting.
[Epoch ablation][dflash-epochs] · [Source plot][dflash-epoch-plot]

The paper provides 100k-example ablation defaults, but the figure's exact target,
draft depth, and nine-epoch schedule are not fully specified. It is not a measured
learning curve for our five-layer GLM drafter.

Repeated passes add optimization and, with resampled anchors, additional token
coverage, not new independent questions. A separate 100k-example ablation raises
math progress from 4.94 to 5.64 by changing anchor sampling. Equal supervised
occurrences and compute were not established, but it illustrates that how existing
data is used matters alongside its size. [Anchor ablation][dflash-anchors]

### GLM-5.3-Flash: one versus three passes

Two Red Hat model-card revisions report checkpoints after one and three completed
passes over the same claimed 1,723,733 prepared examples, with a 99/1 split and
8,192-token cap. The epoch labels start at zero. [First pass][glm-one] ·
[Third pass][glm-three]

| Completed passes | Mean progress / acceptance length | Accepted / drafted tokens | HumanEval progress | Math progress |
| --- | --- | --- | --- | --- |
| 1, labelled epoch 0 | 3.56 | 31.97% | 4.46 | 5.75 |
| 3, labelled epoch 2 | 3.77 | 34.67% | 4.74 | 6.12 |

The arithmetic improvement is 0.21 progress tokens, approximately 5.9%, and
2.70 percentage points of draft-token acceptance. The counter uses
`1 + accepted_draft_tokens / verification_steps`. With eight proposals each step,
this becomes `1 + 8 * acceptance_fraction`. The 5.9% progress gain is not a
measured throughput improvement. [Counter implementation][glm-counter]

Both reports specify temperature-zero, eight-proposal evaluation across nine
datasets. Exact request matching, evaluation effort, and batching controls are
unreported. Their data generation uses temperature one and mixed low/high/max
effort, and their draft blocks are causal. Their teacher revision is not
established as identical to our frozen revision.

These are useful same-family reuse endpoints, not three times as many distinct
examples, a demonstrated plateau, or a minimum-data requirement.

### Supplemental reports and their limits

DistillSpec shows that fixed-data supervised distillation can regress:
CNN/DailyMail acceptance falls from approximately 0.728 at 40k steps to 0.713
at 300k, while XSum is nonmonotonic. The models were already task-fine-tuned T5
models. Other curves change sampling and loss recipes, including refreshing
responses online. These results do not establish a 40k-step GLM stopping rule.
[DistillSpec appendix][distillspec]

An archived NVIDIA recipe reports validation scores 4.24, 4.32, and 4.36 at
80k, 150k, and 306k steps over a fixed two-million-example corpus. Its counter
is nonstandard: the same final checkpoint scores 4.36 there versus 2.99 in the
official evaluator. The diminishing increments are scorer-specific, not evidence
of a production-serving plateau. [Report][nvidia] · [Counter][nvidia-counter]

A Speculators practitioner reports flattening validation and inconsistent serving
gains between 30k and 75k examples. Its `full_acc` is independently masked,
teacher-forced accuracy, not serving acceptance. Warm starts, unequal exposure,
and unresolved generation/history questions prevent conclusions that larger data
hurts or that 30k examples suffice for a fresh GLM drafter.
[Report][practitioner] · [Metric][practitioner-metric] ·
[Unresolved generation issue][practitioner-followup]

## Should we use multiple datasets?

Choose complementary coverage, not a number of source names.

TAPS provides a concrete tradeoff for Llama-3-8B/EAGLE-2 at temperature zero:

| Training composition | MT-Bench progress | MATH-500 progress |
| --- | --- | --- |
| 70k math | 2.54 | 5.28 |
| 70k ShareGPT | 3.57 | 3.81 |
| 35k math + 35k ShareGPT | 3.37 | 4.44 |
| 70k math + 70k ShareGPT | 3.75 | 4.85 |

The 70k mixture compromises between specialties. The 140k mixture improves
both displayed metrics relative to the smaller mixture, but all rows train
for 20 epochs: doubling examples also doubles nominal row visits. Tokens and
compute are not held equal. The study retains source answers rather than
regenerating them with our GLM. [TAPS results][taps]

The result is not universally positive: the paper's temperature-one,
four-benchmark EAGLE-2 mean falls from 3.81 to 3.26 between those mixtures.

OpenPerfectBlend already combines eight sources, with approximately 41.22% of
retained rows from its two dedicated math sources, not necessarily that share
of generated tokens. Adding an upstream source can primarily reweight overlapping
examples. Source overlap and grouped holdouts are covered in the
[dataset-selection report][datasets].

The objective is distinct chat/math/code coverage matching the intended workload.
Neither these results nor the number of source names selects OpenPerfectBlend,
Nemotron, or mixture weights for this project.

## Conditional storage arithmetic

The approved six context taps do not include the raw teacher state `M45`. Together they are
seven distinct 4,096-wide vectors. [Feature contract][contract]

If a layout stores all seven at every captured position, densely and uncompressed
in FP16/BF16:

```text
7 vectors * 4,096 values * 2 bytes = 57,344 bytes = 56 KiB per position
```

| Captured positions | Conditional vector payload, decimal GB |
| --- | --- |
| 100,000 | 5.7344 |
| 1,000,000 | 57.344 |
| 10,000,000 | 573.44 |

This layout and precision are neither mandatory nor approved. Context features
and teacher labels can require different retained positions. Selective retention,
prefix reuse, compression, precision, padding, and metadata change the result.
Retained windows still need states computed with the correct preceding history.

Teacher probabilities can be reconstructed from `M45` through the frozen norm and
output head. Storing all 154,880 probabilities at each position is unnecessary,
although head computation still occurs. The broader 45-boundary diagnostic
capture concerns an analysis subset, not a full-corpus requirement.

For illustration under the hypothetical layout:

- 1,000 prompts with 200 completion tokens each give 200,000 completion positions:
  11.4688 GB of vector payload.
- 1,000 prompts with 2,000 completion tokens each give two million completion
  positions: 114.688 GB of vector payload.

Both exclude input-prefix capture. Neither response length is a measured GLM
max average. These are arithmetic checks, not budget recommendations or GPU-memory
forecasts; checkpoint, optimizer, and other storage costs are separate. Even
free response generation leaves target replay, storage, and training work.

## A bounded plan without several training experiments

The following is a proposal, not an approved corpus size or budget.

### Separate three goals

- **Pipeline proof:** a few dozen bounded turns may exercise generation,
  formatting, capture, masks, training, and checkpoint reload. This is an
  engineering test size, not a research-proven generalization threshold.
- **Useful performance:** needs independent, representative measurements. There
  is no verified minimum example count for this configuration.
- **Published-scale training:** the million-example, repeated-pass recipes show
  investments others made, not prerequisites for our first experiment.

### Measure volume, then approve limits

After provider qualification, a proposed 20–50 representative, bounded turns
could measure response lengths. Set per-response and aggregate limits first;
this small sample cannot characterize rare long responses reliably.

Approve initial generation, captured-position, storage, and training-compute
ceilings, then derive an approximate turn count. Enforce actual cumulative limits
rather than treating average lengths as guarantees.

The [dataset decision][decision] needs a selected corpus and finite limits.
Hardware feasibility belongs to [Choose the training stack and compute setup][stack],
but the data plan must not remain unbounded while waiting for hardware choices.

### Make one run informative

1. Fix grouped train, validation, and final-test splits. Keep duplicate and related
   prompt families together, including cross-source variants. Across checkpoints,
   preserve validation prompts, domain weights, masks, and anchor choices. Keep
   the final test untouched during checkpoint selection.
2. Train one resumable baseline. Preserve optimizer, scheduler, random-number,
   sampler, and data-position state alongside weights. If additional data is
   later approved, immutable incremental shards can preserve provenance; record
   when each enters training. A progressive run supports practical decisions
   but is not a causal data-size ablation. [Checkpoint guidance][checkpoint]
3. Separate cheap diagnostics from serving results. Loss and teacher-forced
   accuracy can count predictions beyond the first mismatch and use different
   conditioning. They do not establish online acceptance or latency. When a
   controlled target runtime is available, measure actual greedy max-mode
   decoding with validated state recovery. Report bonus-inclusive progress,
   draft-token acceptance, and measured speed separately.
4. Inspect domains, proposal positions, and response lengths. Strong math
   results should not conceal poor chat or code behavior.
5. Continue or stop from validation evidence within the budget. If training and
   validation improve, further work may be useful. If training improves while
   validation worsens, inspect overfitting or mismatch. If both flatten, inspect
   optimization, capacity, and alignment; neither pattern automatically demands
   more data. Choose practical gain tolerances in relation to measurement noise.

Keep both the best validation checkpoint and the latest resumable state. This
provides one learning trajectory without requiring several training-mode runs.

## Evidence boundary

Three collectors scoped primary evidence, four researcher tasks checked the
selected curves, source code, and arithmetic, and one isolated synthesis task
combined their reports. Exact table values, plot-derived estimates, author-reported
checkpoints, arithmetic examples, and planning recommendations are distinguished
above. None of the cited training or serving results was reproduced.

Our GLM response lengths, capture throughput, actual cache layout, training
curve, and costs remain unmeasured. No model inference, feature capture, or GPU
training ran during this review. No universal cutoff or required sample count
for this project follows from the published examples.

## Sources

[decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4
[stack]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/5
[contract]: first-drafter-recommendation.md#approved-model-contract
[training]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/models/dflash/utils.py
[hass]: https://arxiv.org/html/2408.15766v3#A1.SS6
[hass-counter]: https://github.com/HArmonizedSS/HASS/blob/38922e43fec95f0bd2993f33aaa6ee82371741a5/evaluation/acceptance_length.py#L13-L19
[eagle]: https://arxiv.org/html/2503.01840v3#S0.F1
[eagle-plot]: https://arxiv.org/html/2503.01840v3/scaletau.svg
[eagle-counter]: https://github.com/SafeAILab/EAGLE/blob/91ae5f2ffa44a6e2cf50b7a1d19d899c7bbd5817/eagle/model/utils.py#L337-L471
[dflash-epochs]: https://arxiv.org/html/2602.06036v2#A1.SS5.SSS1
[dflash-epoch-plot]: https://arxiv.org/html/2602.06036v2/acceptance_length_vs_epoch.svg
[dflash-definition]: https://arxiv.org/html/2602.06036v2#S3.SS1
[dflash-anchors]: https://arxiv.org/html/2602.06036v2#A1.T13
[glm-one]: https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark-preview/blob/cbb0c63917e26ff8de12d723a2d0983811347a53/README.md
[glm-three]: https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark-preview/blob/f1086635509ed26b650946493bcb1cc794655268/README.md
[glm-counter]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/scripts/evaluate/perf_utils.py
[distillspec]: https://arxiv.org/html/2310.08461v2#A3.SS1.SSS2
[nvidia]: https://github.com/NVIDIA/Model-Optimizer/blob/4ce7c470019459088574709b9e93e0297aee5a21/examples/speculative_decoding/doc/dflash_results.md
[nvidia-counter]: https://github.com/NVIDIA/Model-Optimizer/blob/4ce7c470019459088574709b9e93e0297aee5a21/modelopt/torch/speculative/utils.py
[practitioner]: https://github.com/vllm-project/speculators/issues/761#issuecomment-4960537359
[practitioner-metric]: https://github.com/vllm-project/speculators/blob/21033a7bb52b73d067c96e196b4186ff51321efd/src/speculators/models/dflash/metrics.py
[practitioner-followup]: https://github.com/vllm-project/speculators/issues/761#issuecomment-5048274542
[taps]: https://arxiv.org/html/2603.27027v1#Sx4.T1
[datasets]: open-dataset-selection.md#overlap-and-held-out-splits
[checkpoint]: https://huggingface.co/docs/accelerate/usage_guides/checkpoint
