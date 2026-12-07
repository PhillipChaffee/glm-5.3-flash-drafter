# Training-data temperature and total-size clarification

Evidence first checked on 2026-10-24 for the [dataset decision][decision]. The user
questioned the proposed total data size and the published Red Hat drafter's
temperature-one response generation. They later
[selected temperature one with top-p 0.95][temperature-approval].
The later [configuration-pilot plan](configuration-pilot-plan.md) addresses the
user's request to compare several bounded configurations before selecting a recipe.

## Current size decision

The full training-data total remains open. The selected generation-pilot limits
are 65,536 input tokens, 32,768 output tokens per attempt, 50 attempts, and
500,000 accounted output tokens with a two-hour deadline. These are collection
measurements before choosing the training volume. They replace the earlier
opening-request proposal's smaller length and aggregate limits.

The user selected OpenPerfectBlend, English-first requests, retained earlier
reasoning, and response-counted pilot mixtures. Whole prompt families use the
selected 80/10/10 training/validation/final-test split, with selection seed 42.
See the [current decision handoff](../handoffs/dataset-training-contract.md).
Full training/cache/compute limits remain open.

The source pools are:

| Pool | Stored rows |
| --- | --- |
| OpenPerfectBlend | 1,420,909 |
| Nemotron v2, complete release | 6,341,414 |
| Nemotron's named code/chat/math/STEM categories | 1,397,187 |

The four-category Nemotron subset is 23,722 rows, or approximately 1.67%, smaller
than OpenPerfectBlend. The complete Nemotron release is larger. These are stored
rows, not independent usable prompts after extraction, grouping, and filtering.
[Blend card][opb] · [Nemotron distribution][nemotron]

The difference in raw headline counts is not a compelling reason to choose
OpenPerfectBlend. Eligibility and per-category supply matter more. For example,
if coding must make up 40% and its pool has 175,000 rows, the theoretical
without-replacement ceiling is `175000 / 0.4 = 437500` total rows before filters
and deduplication. That is a capacity illustration, not a selected size or a
certified unique-prompt count.

Red Hat's 1,723,733 prepared examples are also not the original OpenPerfectBlend
pool size. Its publication does not provide enough detail to reconstruct the
mapping from source conversations to prepared rows. Do not turn that count into
a required corpus size for our experiment. [Red Hat card][redhat]

## The temperature settings are separate decisions

| Setting | What it controls | Current status / proposal |
| --- | --- | --- |
| Reasoning effort | Prompt conditioning and reasoning behavior | Max remains approved |
| Data-generation temperature | Which continuation is recorded for each input | One with top-p 0.95 is approved |
| Teacher probabilities in the loss | Distribution supplied by the frozen target during replay | Untempered probabilities already approved; no change proposed |
| Provider comparison temperature | How responses are selected for the same-prompt diagnostic | Keep zero to remove deliberate sampling variation |
| Initial evaluation temperature | Decoding behavior used to measure the drafter | Keep the agreed initial zero-temperature evaluation |

At a fixed prefix, changing the sampler does not by itself change the target's
underlying next-token logits. It changes which token is selected, which can then
change subsequent prefixes and predictions. Temperature one samples according to
model probabilities, subject to top-p or other filters; it is not uniform random
word selection. Temperature zero chooses the highest-scoring token, not necessarily
the answer with the best eventual task outcome.

Max effort does not require temperature zero. The temperature-zero provider
comparison also does not require the training corpus to use temperature zero.

## What other drafter projects actually use

Training-response temperature below means the sampler used to produce the saved
responses, not a temperature applied to the training loss.

| Project | Target | Training-response temperature | Evaluation temperature / disclosure limit |
| --- | --- | --- | --- |
| Red Hat DSpark preview | GLM-5.3-Flash | 1.0, with mixed low/high/max effort | 0, top-p 1, eight draft tokens |
| SpecForge / SpecBundle EAGLE-3 | Llama, Qwen, Kimi and other released targets | 0.8 | Evaluation temperature not established by the inspected paper sections/tables |
| NVIDIA DSpark initial synthesis recipe | Qwen3.5-35B-A3B | 1.0, top-p 0.95, top-k 20, presence penalty 1.5 | Released results at 0 and 1; later SWE traces have a separate, undisclosed generation policy |
| DeepSpec preparation example | Qwen3-4B, non-thinking | 0.7, top-p 0.8, top-k 20, min-p 0 | An example, not a generation log for every checkpoint |
| SPEED-Bench custom EAGLE-3 training | GPT-OSS-120B | Randomized between 0 and 1, with randomized effort | Zero unless otherwise stated; effort differs for particular experiments |

Sources: [Red Hat][redhat], [SpecForge][specforge], [NVIDIA synthesis][nvidia-synthesis],
[NVIDIA checkpoint][nvidia-card], [DeepSpec example][deepspec-example], and
[SPEED-Bench][speedbench].

The original DSpark paper says its Qwen/Gemma responses were generated using
recommended sampling settings for each target, with non-thinking generation and
evaluation. Its evaluation uses temperature one; the paper does not enumerate
every target's generation values. [DSpark paper][dspark]

Nonzero generation temperatures are therefore normal published practice, not an
anomaly unique to Red Hat. They are not proof that every project should choose
the same number.

### What Red Hat actually establishes

The pinned card explicitly reports regeneration at temperature one and evaluation
at zero. It supplies neither a reason for choosing exactly one nor a
zero-generated training control. Generation top-p, top-k and effort-mixture
weights are undisclosed. Its evaluation top-p of one must not be assigned to
the data-generation run. [Red Hat card][redhat]

This is direct feasibility evidence for a sampled training corpus used by a
greedy-evaluated GLM-family drafter, not a controlled temperature comparison.

## What GLM's publisher recommends

The frozen target's generation metadata specifies temperature 1.0 and top-p 0.95.
The current official guide explicitly recommends temperature one, top-p 0.95,
and max effort. The pinned model card recommends max for benchmark reproduction.
[Pinned generation config][glm-generation] · [Official usage guide][glm-guide] ·
[Pinned card][glm-card]

The guide is an inference recommendation, not a drafter-data-temperature ablation.
No explicit warning against greedy decoding for this exact GLM was found in the
checked card, vendor guide, or pinned Transformers model guide. A warning from
Qwen documentation must not be imported as a GLM-specific finding.
[Transformers guide][transformers-guide]

Using temperature one and top-p 0.95 for our data would follow the target's
published sampling recommendation. It would not reproduce every undisclosed
detail of Red Hat's recipe, whose effort mixture also differs from our max-only
decision.

## Why sampled responses can teach a greedy drafter

Consider an illustrative prefix where the target gives three tokens probabilities
of 60%, 30%, and 10%. Greedy generation records the first token. Sampling can
record another plausible token and thereby expose a different continuation.
These numbers illustrate the mechanism; they are not a measured GLM result.

Our approved loss does not automatically treat the sampled token as its only
correct label. Replay reconstructs the frozen target's untempered distribution.
Teacher-argmax cross-entropy teaches its highest-probability token, while total
variation teaches distribution matching. Confidence receives its separate target.
[Approved loss](first-drafter-recommendation.md#approved-loss-contract) ·
[Pinned loss definitions][loss]

After the recorded token, the next lesson starts from that actual recorded
history. The Markov head also uses the recorded previous token. Recomputing
teacher probabilities does not erase the difference between sampled and greedy
histories.

The rationale for sampling is broader coverage of plausible continuation states,
including alternative reasoning and code paths. With a finite budget, however,
it can reduce the relative exposure to greedy-deployment histories. Approximate
distribution matching can also get close argmax contests wrong. Diversity is a
rationale, not a guarantee of improved greedy acceptance.

One sampled response per distinct input remains one response, not several
responses or additional questions. Distinct temperature-zero prompts already
provide considerable variation too.

## A relevant temperature ablation exists

DistillSpec Appendix C.1.3, Figure C.17 compares data-generation temperatures
0.01 and 1.0 for teacher-generated and student-generated responses. The setting
is XSum summarization with T5-v1.1 XL, 3B, as teacher and Small, 77M, as draft.
Teacher and draft loss temperatures remain fixed at one. Training uses batch
32 and 300,000 steps. [Temperature ablation][distillspec] ·
[Training details][distillspec-training]

Approximate endpoints from the published teacher-generated-response plot are:

| Distillation loss | Data temperature 0.01 | Data temperature 1.0 |
| --- | --- | --- |
| Jensen-Shannon | 68.5% acceptance | 73.9% acceptance |
| Total variation | 69.4% acceptance | 73.4% acceptance |

These are plot-derived estimates, not exact tabulated measurements. The local
figure does not explicitly identify evaluation temperature. Equal training steps
do not establish equal tokens or total compute, and 0.01 is not exact zero.
This is a different model, task and distillation setup, not a study of our fixed
GLM corpus. [Source plot][temperature-plot]

A multilingual drafter study generates responses at 0, 0.3, 0.7 and 1 to cover
target-output variability, but its ablations vary training stages and data size
rather than isolating generation temperature. [Study][multilingual]

This provides evidence beyond recipe convention, but no controlled result found
here establishes that one is best for our max-reasoning GLM drafter at a fixed
budget. It is also a different question from the earlier investigation of
low/high/max reasoning effort.

## Selected sampling and outstanding size decision

Use the approved max effort and temperature one/top-p 0.95 for response generation.
Temperature zero remains the provider-comparison and initial evaluation control.
The approved untempered loss stays unchanged. The user selected a single
generation policy rather than the later proposed temperature comparison.

Reproducibility comes from freezing raw outputs, tokenization, revisions and
the generation manifest, then reusing those artifacts. It does not require
future API calls to recreate the same sampled text. A fixed data-selection seed
is also distinct from a model-generation random seed.

The full training total remains open. The next human input is a finite resource
budget for the first reference run, feature capture, storage, and training. The
provider-qualified length pilot then measures captured positions and retained
completion lengths under the chosen generation policy. Those measurements can
size a first training tranche with a hard ceiling and one resumable training run.

The raw source-pool count cannot supply that ceiling, and the published 1.72M-row
run is not a minimum. A small pipeline-check corpus and a performance-training
corpus must not be described as interchangeable. [Data-scaling review](drafter-data-scaling.md)

## Published practice for controls 21–24

Checked on 2026-10-25 after the user requested precedent for every control.
A generation input cap, an output cap, and a training sequence cap constrain
different quantities. A tool default also does not establish a released checkpoint's
actual collection configuration.

### Control 21: generation input length

The Red Hat GLM card reports an 8,192-token training sequence cap. It does not
disclose an input-only cap for response regeneration. Its 16,384-token evaluation
server context is another separate setting. [Red Hat card][redhat]

NVIDIA's Qwen3.5-35B-A3B synthesis example sets an 8,192-token server context and
total-length allowance, with at most 4,096 generated tokens. Its client estimates
input tokens as message-content characters divided by three. It stops adding
turns when that estimate plus the requested output exceeds the total allowance.
This is not an exact tokenizer-based input check. [Example configuration][nvidia-synthesis] ·
[Query implementation][nvidia-query]

For further context, DFlash reports maximum training sequence lengths of 3,072
tokens, or 4,096 for Qwen3-Coder. These are training lengths, not input-only
generation limits. [Training appendix][dflash-training]

No reviewed source establishes 65,536 as a standard GLM generation input cap.
Our selected cap is a generous observation ceiling for retained reasoning histories.
It does not select a 65,536-token training sequence or establish its resource feasibility.

### Control 22: generated output length

| Source | Output limit | Evidence type |
| --- | --- | --- |
| DeepSpec Qwen3-4B preparation | 4,096 | Non-thinking example configuration, also the generator's CLI default. [Example][deepspec-example], [generator][deepspec-generator] |
| NVIDIA Qwen3.5-35B-A3B initial DSpark synthesis | 4,096 | Checked-in thinking-mode recipe with an 8,192-token combined allowance. [Configuration][nvidia-synthesis] |
| Speculators response regeneration | 8,192 | Generic CLI default, not proof of Red Hat's generation configuration. [CLI documentation][speculators-cli] |
| SpecForge Qwen3.6-27B reasoning profile | 32,768 | Default inside this named example profile. [Profile script][specforge-reasoning-profile] |
| SpecForge general regeneration walkthrough | 98,304 | Documentation example, not a disclosed value for every SpecBundle training run. [Walkthrough][specforge-data-guide] |
| Red Hat GLM-5.3-Flash checkpoint | Undisclosed | The card's 8,192 value is a training sequence cap. [Card][redhat] |

The selected 32,768-token cap has a direct reasoning-workflow precedent. It is not
a demonstrated optimum for max-effort GLM or a universal framework default.

### Control 23: total generation attempts

Speculators defaults to no row cap and shows a command limited to 1,000 source
rows. DeepSpec's sample limit also defaults to no cap. Both settings count source
work items rather than our retry-inclusive generation attempts.
[Speculators CLI][speculators-cli] · [DeepSpec generator][deepspec-generator]

Published scale is much larger: SpecForge describes approximately 1.4M regenerated
conversations, and DSpark describes 1.3M prompt samples. Red Hat reports 1,723,733
prepared examples. These units are not interchangeable, and none establishes
the number of attempted API calls. [SpecForge][specforge] · [DSpark][dspark] ·
[Red Hat][redhat]

DFlash uses about 800K training-mixture samples and defaults to 100K samples for
its ablations. Those are trained comparisons, not 50-call engineering checks.
[DFlash experiments][dflash-experiments]

The inspected publications do not disclose a matching 50-attempt measurement
pilot. Fifty is our selected inspection batch, not a literature-backed
training-corpus size or a useful-performance threshold.

### Control 24: aggregate tokens and time

The reviewed regeneration tools expose dataset/sample limits and per-response
limits. They do not supply a shared 500,000-output-token pilot default.
NVIDIA's synthesis recipe sets a four-hour scheduler limit per array job.
That is a job configuration, not the measured end-to-end duration of collection.
[NVIDIA recipe][nvidia-synthesis]

Our 500,000-token and two-hour limits are operational ceilings for one initial
measurement batch. The reviewed sources do not establish those exact values as
standard or optimal. Keep these pilot allowances distinct from a final training budget.

## Verification boundary

The original review used two direct general researchers for recipes, target
guidance, the approved loss, and selected temperature-ablation sources.
Source-pool arithmetic was checked in memory. The later controls 21–24 review
inspected fixed recipe files, their implementations, and published papers/cards.
No provider request, dataset generation, training, feature capture, or GPU
experiment ran. Published performance was not reproduced.

## Sources

[decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4
[temperature-approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6397056581
[opb]: https://huggingface.co/datasets/mlabonne/open-perfectblend/blob/af60f3c18201652a83a93f46fcfee1b646ba3df7/README.md
[nemotron]: https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2
[redhat]: https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark-preview/blob/1972f1f0ebb5c1219e0a1f3344d642c857f5dfb4/README.md
[specforge]: https://arxiv.org/html/2603.18567v1#S6
[nvidia-synthesis]: https://github.com/NVIDIA/Model-Optimizer/blob/84d9f27e964aaaf96ea77ef1f144ca3fba3a8e18/tools/launcher/examples/Qwen/Qwen3.5-35B-A3B/hf_synth.yaml
[nvidia-card]: https://huggingface.co/jinzex/Qwen3.5-35B-A3B-DSpark/blob/9aede6f56fa546dbf1f62fe9974d596620fae201/README.md
[deepspec-example]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/prepare_data.sh
[dspark]: https://arxiv.org/html/2607.05147v1#S4.SS1
[speedbench]: https://arxiv.org/html/2604.09557v2#A9
[glm-generation]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/generation_config.json
[glm-guide]: https://docs.z.ai/guides/llm/glm-5.3-flash#how-to-use
[glm-card]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/README.md
[transformers-guide]: https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/docs/source/en/model_doc/glm5_next.md
[loss]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/losses/eager.py#L92-L142
[distillspec]: https://arxiv.org/html/2310.08461v2#A3.F17
[distillspec-training]: https://arxiv.org/html/2310.08461v2#A2.SS3
[temperature-plot]: https://arxiv.org/html/2310.08461v2/anchor_sampling_temperature_xsum.svg
[multilingual]: https://arxiv.org/html/2406.16758v2#S2.SS3
[nvidia-query]: https://github.com/NVIDIA/Model-Optimizer/blob/84d9f27e964aaaf96ea77ef1f144ca3fba3a8e18/tools/launcher/common/query.py#L187-L225
[deepspec-generator]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/generate_train_data.py#L12-L35
[speculators-cli]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/docs/cli/response_regeneration.md
[specforge-reasoning-profile]: https://github.com/sgl-project/SpecForge/blob/fddcb4ad37733a821708170df28cac2f7bb6ea05/examples/data_regeneration/run_qwen_sharegpt_regeneration.sh
[specforge-data-guide]: https://github.com/sgl-project/SpecForge/blob/fddcb4ad37733a821708170df28cac2f7bb6ea05/docs/sections/basic_usage/data_preparation.md
[dflash-training]: https://arxiv.org/html/2602.06036v2#A1
[dflash-experiments]: https://arxiv.org/html/2602.06036v2#S5
