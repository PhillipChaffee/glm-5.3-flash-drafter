# Thinking-mode training and draft-token acceptance

Evidence reviewed on 2026-10-24 for
[Define the first dataset and per-turn training contract][decision].
This follows the [published DSpark recipe review](dspark-data-and-reasoning.md).

After this review, the user [chose the max-generated baseline][max-choice] for
budget reasons, with initial evaluation also at max. The effort-comparison pilot
below is a possible later experiment, not part of the approved first baseline.

## Answer

**The available evidence establishes neither that max-generated training data
is worth its extra cost for a drafter evaluated at max, nor that cheaper data
performs equivalently there.** The closest training-mixture reports concern
Qwen targets evaluated with thinking off. Other results change evaluation mode,
training objectives, datasets, or checkpoints.

For this project, the relevant comparison is different training-data generation
policies, with the frozen GLM target evaluated at max throughout. Generating
non-thinking data must not silently become serving the target non-thinking.

At temperature zero, genuine thinking controls can change the model's input and
continuation, potentially changing its final answer. Output-format controls can
instead merely hide or relocate reasoning. For our frozen GLM revision,
**low, high, and max all open a thinking block**. Low is not a non-thinking mode.
[Frozen GLM template][glm-template]

Max is the pinned template's default, but a default does not establish what most
users select. The user's intended max-mode workload can be chosen without a
population-usage claim. [Pinned GLM card][glm-card]

## Evidence map: which variable changes?

Performance numbers below are published or author-reported, not independently
reproduced. Implementation claims come from inspected pinned source. The research
threads executed CPU template-rendering checks only. Recommendations are inference.

| Evidence | Training comparison | Evaluation comparison | What it establishes |
| --- | --- | --- | --- |
| DFlash author discussion | Non-thinking-only versus mixed, apparently | Fixed non-thinking | Qualitative similarity in that setting |
| SpecForge trainer report | Generation changed to non-thinking | Explicitly non-thinking | Reported improvement, incomplete controls |
| DFlash paper | Separate thinking/non-thinking drafts | Thinking versus non-thinking | Both variables change |
| DFlash practitioner reports | Same reported draft/setup | Thinking on versus off | Evaluation sensitivity, not training benefit |
| Red Hat EAGLE-3 cards | Different trained heads and recipes | Actual thinking flag undocumented | Checkpoint comparison, not causal isolation |
| GPT-OSS DFlash cards | No training-effort comparison | Numeric results at medium only | Reference performance; low-effort claim unquantified |
| Draft-OPD | Data, objective, and state exposure change | Fixed thinking in relevant comparison | Optimization result, not effort ablation |
| TAPS | Math/chat domain mixtures | Fixed target, no tested thinking control | Domain specialization, not effort mixing |
| SPEED-Bench | Random effort within one recipe | Usually medium | Mixed-effort recipe, no mixture ablation |

### Direct training-mode reports

In the [DFlash author reply][dflash-training-reply], the author writes:

> We tested both, and both approaches lead to similar acceptance lengths when evaluated with thinking mode turned off.

The [question][dflash-training-question] contrasts non-thinking-only training with
mixed training. That is the nearest grammatical reading of "both," although the
reply does not restate the recipes. It separately says the paper trained one
model with thinking traces and another without. No numerical lengths, mixture
weights, budgets, uncertainty, or thinking-on evaluation matrix accompany the
reply. This is useful qualitative testimony, not demonstrated numerical equivalence.

In the [SpecForge trainer report][specforge-mode-report], a Qwen3-8B/DFlash
practitioner says disabling thinking during regeneration improved acceptance
length by **about 20–50%**, with evaluation explicitly using
`enable_thinking=False`. The baseline generation mode is implied rather than
documented in a paired manifest; workloads, budgets, temperature, draft length,
and run commits are incomplete.

The [later PerfectBlend scores][specforge-later-run] belong to a different run,
not paired endpoints for that percentage. Later alignment and context-leakage
fixes complicate reproduction, but unknown run commits prevent attributing a
particular defect to the quoted result. [Implementation fixes][specforge-fixes]

Neither report evaluates the cheaper-data drafter against a fixed thinking/max
target. The non-thinking-target results do not establish the reverse transfer.

## Numerical results: acceptance depends on what stayed fixed

### Published DFlash: training and evaluation both change

The DFlash paper's [non-thinking results][dflash-nonthinking] and
[thinking results][dflash-thinking] report the following for Qwen3-8B on
MATH-500 at temperature zero:

| Training / evaluation | Reported acceptance length | Derived draft-only accepted tokens | Speedup |
| --- | --- | --- | --- |
| Non-thinking / non-thinking | 7.87 | 6.87 | 6.08× |
| Thinking / thinking | 5.82 | 4.82 | 4.64× |

The [metric definition][dflash-metric] includes one verifier token in acceptance
length. The draft-only column is subtraction, not an independently reported
measurement. Block size 16 includes an anchor, leaving 15 draft proposals.

These H200/Transformers results share a published recipe of roughly 800,000
prompts, six epochs, and a 3,072-token training window. Equal retained tokens and
supervision exposure across arms are not established. Non-thinking output is
capped at 2,048 tokens; the thinking table's cap is undisclosed. Each speedup
also uses its corresponding autoregressive baseline. The result does not isolate
training-mode choice or evaluation-mode difficulty. [Training details][dflash-training]

In particular, the missing result is the non-thinking-trained drafter evaluated
against the thinking target. The 7.87 figure does not fill that cell.

### Practitioner reports: evaluation changes without reported retraining

Two reports in the DFlash discussion show higher reported acceptance with
thinking enabled:

| Reported target | Evaluation | Reported acceptance length | Draft tokens/second |
| --- | --- | --- | --- |
| Qwen3.5-4B | Thinking on | 7.08 | 85.14 |
| Qwen3.5-4B | Thinking off | 6.48 | 85.03 |
| Qwen3.5-35B-A3B, 4-bit | Thinking on | 9.49 | 120.8 |
| Qwen3.5-35B-A3B, 4-bit | Thinking off | 8.20 | 79.5 |

The [4B author report][dflash-4b-modes] uses eight MATH-500 samples on a Mac.
Its 3.23× versus 2.84× speedup partly reflects different autoregressive baselines:
26.38 versus 29.99 tokens/second, while speculative throughput barely changes.
Temperature, precision, draft length, and repetitions are missing.

The [35B corrected comparison][dflash-35b-correction] uses the same hard-math
prompt. [Later details][dflash-35b-details] specify temperature zero, a 400-token
cap, and an M4 Pro with 64 GB. However, the supplied code revision postdates the
measurements, and exact invocations and output lengths are absent. A 400-token
run could compare unfinished reasoning against a completed non-thinking answer.
Inconsistent reported baseline/speedup multiples are omitted here.

The original report's apparent collapse compared math with tool-call JSON; the
reporter corrected that framing. Even the corrected results measure evaluation
behavior, not whether thinking-generated training data caused the difference.

## Beyond DFlash: trained heads and adjacent ablations

### EAGLE-3: actual separate heads, confounded comparison

Pinned Red Hat cards publish these results for a [non-thinking-trained head][eagle-off]
and a [thinking-trained head][eagle-on] for Qwen3-8B, with five speculative tokens:

| Benchmark | Non-thinking-trained head: acceptance length | Thinking-trained head: acceptance length |
| --- | --- | --- |
| HumanEval | 2.60 | 3.42 |
| Math | 2.72 | 3.74 |
| Summarization | 2.25 | 2.69 |

**The actual evaluation thinking flag is undocumented.** The cards also differ
in training corpora, reported temperature (0.6 versus 0), GPU/tensor-parallel
setup, benchmark procedure, and software versions. Their configurations differ
in draft vocabulary size (32k versus 64k) and RoPE settings. Training budgets are
unknown. The higher scores are not an isolated effect of thinking traces.
[Non-thinking-head config][eagle-off-config] · [Thinking-head config][eagle-on-config]

### GPT-OSS: medium numbers, unquantified low-effort claim

The [20B][gptoss20] and [120B][gptoss120] DFlash cards say low effort improves
acceptance, but provide no numerical low/medium/high comparison.

Their medium-only, H200/SGLang, concurrency-one acceptance lengths are:

| Target | Draft proposals | MATH-500 | GSM8K | HumanEval | MT-Bench |
| --- | --- | --- | --- | --- | --- |
| GPT-OSS-20B | 7 | 5.1 | 4.7 | 4.3 | 4.2 |
| GPT-OSS-120B | 9 | 5.4 | 5.3 | 4.4 | 3.7 |

The 120B card's columns labelled 4/6/10 are block sizes, not effort levels.
Temperature-zero usage examples do not establish the tables' sampling settings.
No training-effort benefit is measured, and these two targets are not comparison
arms for an effort experiment.

### Draft-OPD: fixed-thinking improvement, but more than a data change

[Draft-OPD][opd-results] evaluates Qwen3-4B in thinking mode at temperature zero,
with an 8,192-token cap. Across seven benchmarks, DFlash supervised training
averages acceptance length 5.51 and 4.33× speedup, versus 5.96 and 4.86× for
Draft-OPD.

The intervention combines 16,000 additional math/code prompts, online
target-assisted responses, replay of draft-error states, and acceptance-aware
KL optimization. It does not isolate generation effort.

The [data-only supervised-training ablation][opd-ablation] is particularly
relevant: DFlash speed changes from 4.88× to 5.14× on math, but 4.77× to 4.67×
on HumanEval and 2.96× to 2.74× on MT-Bench. Those figure values are speedups,
not acceptance lengths. The paper reports approximately matched overall training
FLOPs, but does not establish matched supervised-token exposure for every
data-only arm. [Training budget][opd-budget]

The defensible inference is that additional reasoning-oriented data alone need
not help every workload, not that low equals max. The paper's non-thinking
result changes both training and evaluation and uses a different output cap;
it does not provide the missing cross-evaluation.

### TAPS: domain matching is not effort matching

[TAPS][taps-results] compares nominally 70,000-example math, ShareGPT, and
35k+35k mixtures for a fixed Llama-3-8B-Instruct target at temperature zero:

| Method / evaluation | Math training | ShareGPT training | Mixed training |
| --- | --- | --- | --- |
| EAGLE-2 / MT-Bench | 2.54 | 3.57 | 3.37 |
| EAGLE-2 / MATH-500 | 5.28 | 3.81 | 4.44 |
| HASS / MATH-500 | 5.35 | 3.98 | 5.02 |
| HASS / SVAMP | 3.13 | 4.44 | 4.15 |

These are reported acceptance lengths. Specialization helps some matching
benchmarks but is not universally beneficial even across math tasks.

The [preparation code][taps-data] retains dataset answers rather than regenerating
target responses. MathInstruct mixes chain-of-thought and program-of-thought;
that is not a target-effort mixture. Equal tokens/compute are unestablished, and
an epoch-count discrepancy between source and report remains. No corresponding
wall-clock speed table is supplied for these data-only arms.

### Other recipes do not supply the missing comparison

- [SPEED-Bench][speedbench] trains a GPT-OSS-120B EAGLE-3 head with 500k samples,
  random reasoning effort, and temperatures from 0 to 1. It does not ablate the
  effort mixture. Appendix K's low/medium columns measure vocabulary coverage,
  not acceptance from differently trained heads.
- [EAGLE-3][eagle-paper] adds OpenThoughts-114K for an R1-distilled target without
  a removal ablation.
- [Medusa-2's self-distillation example][medusa] also updates the target backbone;
  it is not a fixed-target training-effort comparison.
- A [reused MTP-head report][mtp-report] supplies throughput, not acceptance,
  and changes two reasoning-related settings. Head reuse is not a new training
  comparison.

These broaden architectural coverage without supplying the required fixed-max
training comparison. Existing DSpark and other recipes remain in the
[earlier overview](dspark-data-and-reasoning.md).

### Metric conventions matter

Acceptance length is often tokens advanced per verification, not accepted draft
tokens alone. Inspected [vLLM][vllm-acceptance] and [HASS][hass-acceptance] metrics
add one; [SGLang's completion/verification ratio][sglang-acceptance] includes
non-draft target tokens.

[DFlash's benchmark][dflash-aggregation] averages per-response acceptance means.
Its [MLX implementation][mlx-metric] includes target tokens in yields; benchmark
boundary yields further complicate conversion. Practitioner acceptance lengths
above therefore remain as reported. They should not be divided by draft length
and labelled acceptance rates.

## Temperature zero: generation control versus output packaging

### Inspected implementation

[vLLM selects greedy sampling at temperature zero][greedy-vllm]. The inspected
[Transformers implementation][greedy-transformers] takes the highest-scoring
token after processing next-token scores and appends it to the prefix.

Greedy decoding therefore chooses the highest-scoring token for the full current
prefix. Different mode instructions or generated reasoning can change later
scores and final answers. They need not change every answer. Deterministic
selection given fixed scores does not make different inputs equivalent.

### Executed CPU check: verified input differences

Research-thread checks used Python 3.14.7, Jinja2 3.1.6, and MarkupSafe 3.0.3.
All assertions passed. The fixture was one user message, `What is 2 + 2?`, no
tools, and an assistant generation prompt. No tokenization, logits, or model
generation was tested.

For pinned [Qwen3-8B][qwen-template], the exact rendered relationship was:

```python
on = "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n"
off = on + "<think>\n\n</think>\n\n"
```

Omitting `enable_thinking` matched `on`. Hard-off prefills an empty, closed
thinking block; it does not relocate an identical generated trace. The model was
trained with this distinction. [Qwen training format][qwen-training-format]
Qwen's card also discourages greedy decoding for thinking, so temperature zero
should not be mistaken for its general recommendation. [Qwen card][qwen-card]

The frozen [GLM template][glm-template] rendered:

```text
[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>What is 2 + 2?<|assistant|><think>
[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>What is 2 + 2?<|assistant|><think>
```

High produces the corresponding `High` prefix. All three differ, and all open
`<think>`. Separately passing `enable_thinking=False`, `thinking=False`, or
`thinking={"type":"disabled"}` left each rendering unchanged. Omission and tested
unsupported values, including `"medium"`, fell back to max. `clear_thinking` is
a separate history control.

This agrees with the vendor's [forced-thinking documentation][glm-forced-thinking],
but the check covers the renderer only: an API may reject or process parameters
before rendering.

For reproduction, the check used Jinja's `ImmutableSandboxedEnvironment` with
`trim_blocks=True`, `lstrip_blocks=True`, and `jinja2.ext.loopcontrols`. It
asserted the complete strings above, equality of omitted Qwen mode with on,
inequality of all three GLM effort strings, invariance under each tested disable
flag, and max fallback for `None`, `"LOW"`, `"none"`, and `"medium"`.

The inspected asset SHA-256 values were:

| Asset | SHA-256 |
| --- | --- |
| Frozen GLM template | `2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4` |
| Pinned Qwen tokenizer configuration | `d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101` |

The original scratch assertion script's SHA-256 was
`bc6a42d1e71441f1a7899a7788a82ffc480f3eb8050c577d849c1405d73d1ce0`.
These records document a rendering check, not token-ID or generated-answer parity.

### Packaging can be the same reasoning in another field

In [vLLM][vllm-hide-reasoning], `include_reasoning=False` excludes reasoning from
the response while reasoning tokens are still generated. In
[llama.cpp][llamacpp-reasoning], `--reasoning-format none` leaves raw thoughts in
`content` rather than extracting them into a separate field.

Those are output-handling choices. Hiding reasoning does not save its generation
compute. Stripping a trace from a saved training row also removes the prefix
under which its answer was generated.

We did not execute paired same-prompt greedy generation for this frozen GLM
checkpoint. The supported conclusion is that genuine mode changes can change
answers, not a measured frequency of answer differences at temperature zero.

## Cost question and approved first baseline

The user's spending rule cannot yet be evaluated from these public results.
No demonstrated improvement in these sources does not mean max data provides
no improvement.

The most informative bounded comparison would be:

1. Generate low and max responses for the same approved chat/code/math prompts,
   using the frozen target and recorded generation settings. Measure whether
   low is actually cheaper.
2. Train two otherwise matched drafts. Control architecture, objective, optimizer,
   history format, supervised tokens/anchors, and context-window sampling.
   Matching prompt counts alone does not match training exposure.
3. Evaluate both against the target at max, using identical held-out prompts,
   draft length, temperature, precision, and output limits. Separate reasoning
   and final-answer positions; record truncation.
4. Report accepted/proposed draft tokens, bonus-inclusive progress per verification,
   latency, generation cost, and paired uncertainty. Keep both token-normalized
   learning comparisons and budget-normalized cost comparisons.

Max collection is justified if its measured max-serving benefit meets the user's
threshold and warrants the extra cost. Cheaper collection is justified if it
meets a predefined acceptable-loss bound, not merely because a small experiment
fails to detect a difference. Deployment volume and generation prices are still
needed for a financial break-even estimate.

If only one uncompared baseline is possible, mode-matched max data is defensible
against an unmeasured distribution shift. That is a cautious baseline, not proven
superiority.

The exact remaining question is: with draft architecture and supervision exposure
held fixed, do max-generated responses improve acceptance and latency against
this frozen GLM target serving at max, relative to lower-cost low-generated
responses, sufficiently to justify their incremental collection cost?

The user chose that single max baseline. The proposed comparison is deferred;
corpus, provider, and per-turn details remain open under the
[dataset decision][decision]. The [hosted-generation review](hosted-generation-and-feature-capture.md)
explains which stages can use an existing provider to reduce self-hosted compute.

## Verification boundary

Three native general collectors scoped the evidence. Four researcher tasks
verified the selected leads and controls, including one CPU rendering experiment;
one isolated synthesis task combined their reports. The search covered papers,
appendices, model cards, and author/practitioner discussions across DSpark,
DFlash, EAGLE variants, HASS, Medusa, MTP, and conventional draft-model leads.
It was bounded, not exhaustive.

No model weights, training datasets, logits, generated answers, or GPU performance
were produced in this review. Published performance results remain unreplicated.
The unresolved risk is choosing expensive or cheap training data without measuring
its effect on max-serving acceptance.

## Sources

[decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4
[max-choice]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6388565084
[glm-template]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/chat_template.jinja
[glm-card]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/README.md#L45-L46
[dflash-training-question]: https://github.com/z-lab/dflash/issues/42
[dflash-training-reply]: https://github.com/z-lab/dflash/issues/42#issuecomment-4130711717
[specforge-mode-report]: https://github.com/sgl-project/SpecForge/issues/455#issuecomment-3844692956
[specforge-later-run]: https://github.com/sgl-project/SpecForge/issues/455#issuecomment-3894270322
[specforge-fixes]: https://github.com/sgl-project/SpecForge/pull/473
[dflash-nonthinking]: https://arxiv.org/html/2602.06036v1#S4.T1
[dflash-thinking]: https://arxiv.org/html/2602.06036v1#S5.T2
[dflash-metric]: https://arxiv.org/html/2602.06036v1#S3.SS1
[dflash-training]: https://arxiv.org/html/2602.06036v1#A1.SS1
[dflash-4b-modes]: https://github.com/z-lab/dflash/issues/60#issuecomment-4248521335
[dflash-35b-correction]: https://github.com/z-lab/dflash/issues/60#issuecomment-4254479841
[dflash-35b-details]: https://github.com/z-lab/dflash/issues/60#issuecomment-4269630876
[eagle-off]: https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/blob/08610ffa01dd9f16731fe8f627b85905b6aa51c4/README.md
[eagle-on]: https://huggingface.co/RedHatAI/Qwen3-8B-Thinking-speculator.eagle3/blob/7073be9cfb319c1cbf84d3f4c7592ee9fcdc31a5/README.md
[eagle-off-config]: https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/blob/08610ffa01dd9f16731fe8f627b85905b6aa51c4/config.json
[eagle-on-config]: https://huggingface.co/RedHatAI/Qwen3-8B-Thinking-speculator.eagle3/blob/7073be9cfb319c1cbf84d3f4c7592ee9fcdc31a5/config.json
[gptoss20]: https://huggingface.co/z-lab/gpt-oss-20b-DFlash/blob/d53f6551543204c859e8bbaaddbd15d11b447af9/README.md
[gptoss120]: https://huggingface.co/z-lab/gpt-oss-120b-DFlash/blob/1278df34f0a7bd2c8588a27f49048aaa05c7db00/README.md
[opd-results]: https://arxiv.org/html/2605.29343v3#S5.T1
[opd-ablation]: https://arxiv.org/html/2605.29343v3/ablation.svg
[opd-budget]: https://arxiv.org/html/2605.29343v3#A1
[taps-results]: https://arxiv.org/html/2603.27027v1#Sx4.T1
[taps-data]: https://github.com/Moe-Zbeeb/TAPS/blob/6234472516ef574612f0066e841189bd1b33c24e/Eagle-Code/eagle/data/prepare_eagle3_data.py#L15-L45
[speedbench]: https://arxiv.org/html/2604.09557v2#A9
[eagle-paper]: https://arxiv.org/html/2503.01840v2#S4
[medusa]: https://arxiv.org/html/2401.10774v3#S2.SS3.SSS2
[mtp-report]: https://github.com/ggml-org/llama.cpp/pull/22673#issuecomment-4378347195
[vllm-acceptance]: https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/spec_decode/metrics.py#L86-L90
[hass-acceptance]: https://github.com/Moe-Zbeeb/TAPS/blob/6234472516ef574612f0066e841189bd1b33c24e/Hass-Code/evaluation/acceptance_length.py#L13-L21
[sglang-acceptance]: https://github.com/sgl-project/sglang/blob/e67a0d488d905661e621342912874bc7893f1d94/python/sglang/srt/managers/tokenizer_manager.py#L1873-L1894
[dflash-aggregation]: https://github.com/z-lab/dflash/blob/8b3e2e9d17acfe6abe320ce2984c93bab2b96965/benchmark.py#L209-L218
[mlx-metric]: https://github.com/z-lab/dflash/blob/1fe684b00efba56490d920d15eeb9ba6e4471751/dflash/model_mlx.py#L347-L468
[greedy-vllm]: https://github.com/vllm-project/vllm/blob/e7473bf6862289f0647d1f4b01498288b181e063/vllm/sampling_params.py#L615-L620
[greedy-transformers]: https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/generation/utils.py#L3235-L3273
[qwen-template]: https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/tokenizer_config.json
[qwen-training-format]: https://arxiv.org/html/2505.09388v1#S4.SS3
[qwen-card]: https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/README.md
[glm-forced-thinking]: https://docs.z.ai/guides/capabilities/thinking-mode#default-thinking-behaviour
[vllm-hide-reasoning]: https://github.com/vllm-project/vllm/blob/e7473bf6862289f0647d1f4b01498288b181e063/docs/features/reasoning_outputs.md#L359-L379
[llamacpp-reasoning]: https://github.com/ggml-org/llama.cpp/blob/f3269ef96aee8c9ec8a3a89a14025e33641827e3/tools/server/README.md#L234-L243
