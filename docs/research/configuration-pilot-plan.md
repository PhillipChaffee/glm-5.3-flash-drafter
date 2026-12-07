# Configuration controls and bounded pilot proposal

Sources checked on 2026-10-24. The user requested several bounded configuration
pilots, including generation temperature, cache-related controls, target decoding
temperature, and ELSI-assisted target-feature selection.

This expands the desired comparison plan beyond one uncompared configuration.
It does not approve specific arms, a full configuration grid, multiple full-scale
training runs, or spending. Max effort remains the intended target behavior.
Generation temperature zero is the prior approved setting; temperature one with
top-p 0.95 is a proposal under discussion.

## The most important distinction

Different pilots answer different questions:

| Pilot | What runs | What it can establish |
| --- | --- | --- |
| Generation pilot | Target response collection under declared settings | Cost, lengths, finish/cutoff rates, usable yield and task-output checks |
| Training pilot | A bounded drafter training run on a defined corpus/cache | Learning behavior and, with evaluation, the changed recipe's effect on drafting |
| Runtime pilot | An existing trained checkpoint under declared serving settings | Acceptance, latency and throughput for that deployment configuration |

Generation alone cannot establish which corpus trains the better drafter. A
training pilot that remains severely underfit may establish only that the code
runs. An inconclusive ranking is a valid outcome.

The earlier 50-request proposal must not silently become 50 requests per arm.
Reapprove shared and per-arm limits before multiplying configurations.

## Temperature belongs to a stage

For our planned offline replay, the target processes fixed input tokens; it does
not sample a continuation. There is no independent cache sampling temperature.
DeepSpec's extractor forwards saved inputs with `use_cache=False`. That flag
concerns inference execution state, not whether offline features are saved.
[Replay source][replay]

A combined generation-and-capture tool may expose temperature, but that setting
belongs to generating the tokens. The supplied-token extraction step is separate.
[Preparation wrapper][wrapper]

There are instead three real temperature controls:

1. Data-generation sampling temperature selects the recorded continuation.
2. Positive teacher/student loss temperatures change distributions computed from
   logits during training. Our approved loss uses untempered probabilities,
   equivalent to temperature one. API temperature-zero greedy decoding is not
   division by zero in a loss softmax.
3. Target and draft serving temperatures control evaluation-time sampling.

The raw teacher state `M45` permits reconstructing logits through the frozen
target norm/head and then testing different loss weights or positive loss
temperatures without recapturing those same states. Testing their learning effect
still requires a new trained draft. Changing the diagnostic loss on an existing
checkpoint is not that experiment. [Teacher reconstruction][teacher-forward] ·
[Loss definitions][loss]

Positive teacher-temperature scaling preserves argmax mathematically but changes
TV and confidence supervision. It is an objective change, not a harmless cache
option. Retain the approved untempered loss for the first data/feature comparison.
[Approved loss](first-drafter-recommendation.md#approved-loss-contract)

## Configuration audit and priorities

The [illustrated control/metric reference](../learning/guides/pilot-controls-and-metrics.html)
defines top-p and walks through a complete verification round.

| Control | What it is and does | Why it matters | Comparison cost |
| --- | --- | --- | --- |
| Generation temperature and top-p | Temperature changes probability concentration; top-p restricts eligible next tokens during data collection | Changes the sampled histories represented in training | New responses/capture and trained variants for an acceptance comparison |
| Reasoning effort | Sets the requested reasoning behavior through model-specific conditioning | Changes the target behavior we aim to imitate; keep max initially | A changed generation mode needs matching data/capture/training |
| Source/domain weights, languages and task types | Sets which requests enter the corpus and how often they are sampled | Determines coverage and specialization | Reuse already captured examples where possible; retrain |
| History and `clear_thinking` | Chooses which previous messages and reasoning remain in a later turn's input | Changes conditioning and context size; inactive without relevant history | Changed prefixes require matching responses and states |
| Input/output/training sequence limits and cutoff handling | Bounds read/written/training lengths and defines what happens to oversized or unfinished examples | Changes costs and retained-example difficulty | Filtering saved traces may reuse states; new continuations or changed prefixes need capture |
| Optimizer, learning rate and warmup/schedule | The weight-update rule, its step size, and how that size changes during training | Determines whether a short fresh-model run learns stably | Reuse compatible cache; train comparison variants |
| Effective batch size, anchors and training exposure | Examples combined per update, selected prediction start points, and total valid learning occurrences | Changes gradient statistics and which positions receive practice | Reuse required cached positions; retrain with explicit exposure accounting |
| Target-feature taps and count | Selects the internal target-layer snapshots supplied to the drafter | Changes information and projection size; target still executes its full model | Reuse stored taps or recapture missing ones; retrain |
| Feature reduction and normalization | Combines/rescales internal vectors, such as averaging four streams | Changes the information and scale supplied to the drafter | Reuse originals if retained; otherwise recapture, then retrain |
| Draft-block attention and direct feature window | Determines which synthetic draft rows and prior target-feature positions each row can read | Changes conditioning and computational cost | Compatible target data may be reused; train and serve with matching rules |
| Loss weights and positional decay | Sets relative training penalties and weights prediction offsets within a block | Changes which errors training prioritizes | Reuse compatible cache; retrain |
| Draft depth/width/Markov rank | Number of draft layers, representation width, and capacity of the sequential correction | Changes model capacity, speed and data needs; separate from target-layer selection | New architecture/training and validated serving |
| Precision, quantization and feature storage | Number representations used for computation and saved features | Changes numerical behavior, memory and storage | Depends on change; target execution changes need recapture/qualification |

Establish a stable optimizer/LR/exposure baseline before data/feature comparisons.
Keep the approved objective, five-layer backbone and initial feature window for
the first controlled comparisons; later ablations should follow evidence and budget.

The bidirectional draft block is already a deliberate variation from the published
GLM drafter's causal block. A causal/bidirectional comparison is a legitimate
later ablation, not an unexamined correctness toggle. It needs matching training
and serving masks. Target depth is not reduced by reading fewer feature taps.
[Approved architecture and rationale][model-contract]

### Some settings are inactive in particular tests

`clear_thinking` has no history to clear in a single-turn input with no earlier
assistant reasoning. Its effect requires suitable multi-turn fixtures.
[Pinned template][template]

The inspected vLLM revision resets greedy sampling to top-p one, disabled top-k,
and min-p zero. Sweeping those filters through that greedy path does not provide
distinct configurations. Its disabled top-k representation is version-specific;
do not assume another API or CLI accepts the same value. [Greedy handling][greedy]

Provider adherence to requested controls is unverified. Accepted JSON fields
alone do not prove that a setting was honored.

## Correctness prerequisites, not search dimensions

Before interpreting an acceptance gain, establish:

- Correct prompt/history preservation, token identities, document boundaries,
  attention masks, and current-turn supervision masks.
- Synthetic row `j` predicting `a+j+1`, with teacher state at `a+j` and target
  context positions restricted to `a-2048 <= t < a` under the initial control.
- Raw completed-block feature semantics, with raw teacher state `M45` separate and target
  final RMSNorm applied exactly once before the frozen head.
- Valid stop/cutoff handling and versioned resume/cache identity.
- Correct rejection, partial acceptance and state restoration, including GLM's
  linear-attention recurrent state rather than only ordinary KV-cache cropping.
- Verification based on the actual target/proposal distributions used by the
  selected sampling configuration.

For a fixed target decoding policy, an incorrect verifier is not an acceptable
speed/acceptance tradeoff. Greedy continuation after forced rejection must agree
with fresh target-only continuation under the validated numerical contract.
[Target contract][target-contract]

### Concrete adapter hazards in the inspected generator

The pinned upstream generation example is not a ready-made GLM recorder:

- `--repetition-penalty` is sent as `presence_penalty`, a different control.
- Optional reasoning is stored as `thinking`; the pinned GLM template consumes
  `reasoning_content` or inline reasoning. Provider-specific returned fields
  require explicit handling too.
- Finish reasons and usage are not persisted in the saved samples.
- Resume uses output/error line counts, despite concurrent completion ordering,
  rather than source/turn identities and a generation-settings fingerprint.

These are source-inspected integration requirements. They do not establish a
bug in our unimplemented generator or authorize edits to the pinned reference.
[Generator source][generator] · [GLM rendering][template]

## ELSI: which layers and how many?

Two different quantities must be kept separate:

- Target feature taps: the completed target-layer representations supplied to
  the drafter. The initial control reads six taps; six/seven-tap comparisons
  are already an approved direction.
- Drafter depth: the number of transformer layers inside the draft model.
  The baseline has five. ELSI does not choose this depth.

ELSI means Entropy-based Layer Set Iteration. It searches fixed-cardinality
feature sets using matrix entropy of their concatenated representations.
ELSI-C uses conditional CKA, centered kernel alignment, to restrict candidate
extensions while retaining entropy-based scoring. Predictive-token entropy
filtering is a separate token-selection step. [ELSI paper][elsi]

Those are representation diagnostics. They do not directly establish accepted
length, latency, an optimal feature count, or the best draft architecture.
Use the corrected implementation with strict set unions and conditional-CKA
semantics. [Correction record][elsi-correction]

The [paper evaluation review](elsi-evaluation-review.md) records how the authors
trained one-/two-/three-feature variants and measured acceptance. It distinguishes
their modest, model-dependent results and missing runtime controls from our own
historical implementation fixes.

### Small proposed feature shortlist

| Arm | Conditioning | Projection input/output |
| --- | --- | --- |
| Control six | Raw `M20,M28,M32,M36,M40,M44` | `24576 -> 4096` |
| Alternative six | One distinct analysis-supported set `S6` | `24576 -> 4096` |
| Seven | One analysis-supported set `S7` | `28672 -> 4096` |

Run ELSI and ELSI-C as diagnostic searches and deduplicate their suggestions,
rather than automatically training every method/count combination. Predeclare
primary and sensitivity views, pooling/normalization, search constants, seed and
tie rules. If analysis supports a nested `S7 = S6 + one tap`, it makes the count
comparison cleaner. Otherwise acknowledge that identities and count both change.

The primary pool is the 45 completed raw means `M1...M45`. Label the teacher state
`R45 = target_norm(M45)` separately if considered. Normalize each token before
pooling when studying that readout; normalizing a pooled mean is different.
Use common valid-token selections, masks and pooling grids across features within
each sequence. Different generated continuations cannot share identical token
alignment just because they have the same question.

Rank on a representative training-analysis subset, not the final held-out test.
Changing feature order changes projection semantics; seven features change its
shape as well. The same global seed alone need not give matching shared weights,
because different shapes consume different random draws. Copy common initial
tensors or use a stable per-module initialization rule where practical.
[Approved comparison contract][feature-contract]

### Capture reuse is conditional

- Pooled 45-tap statistics can support diagnostics, not tokenwise drafter training.
- Full per-token features for the union of shortlisted taps can support several
  candidates on the same sequences, with validated selection and ordering.
- Missing taps, sequences or definitions require another target replay.
- Broad analysis-subset capture does not require storing all 45 taps for the full
  training corpus. Analysis first, shortlist second, then union capture is one
  way to contain storage; another replay must be budgeted if needed.

Stream means cannot recover discarded individual streams, and pooled means
cannot recover individual token vectors. [Feature capture boundaries][feature-contract]

## What can be reused across other pilots?

| Change | Responses | Raw target-feature cache | Drafter checkpoint |
| --- | --- | --- | --- |
| Generation sampler or changed rendered history | Need that policy's responses | Recapture changed token histories | Train a comparison variant |
| Reweight already captured examples | Reuse | Reuse compatible examples | Train a comparison variant |
| Optimizer/LR/batch/anchor/objective policy | Reuse | Reuse required stored positions/features | Train a comparison variant |
| Feature set/count | Reuse | Reuse only if candidate features exist; otherwise recapture | Train a comparison variant |
| Causal/bidirectional draft mask or draft depth | Reuse | Reuse compatible target data | Train a comparison variant and match runtime behavior |
| Target evaluation temperature/top-p | Reuse the prompt manifest, not necessarily old continuations | No training recapture solely for evaluation | Reuse; run fresh serving evaluation |
| Supported runtime batching or verification-prefix limit | Reuse evaluation prompts | No training recapture solely for evaluation | Reuse, after verifying backend support |

Changed target computation, such as precision, quantization or earlier context,
requires new capture provenance and numerical qualification. Storage downcasting
from existing features does not reproduce execution of a different-precision
target. Removing preceding context invalidates subsequent states; retaining a
suffix of correctly computed states is a different operation.

## Proposed staged experiment

All counts and settings below await budget and user approval.

1. **Prove a training control works.** Use a separately capped engineering sample
   for input/mask/feature agreement, teacher-logit parity, loss behavior,
   checkpoint reload and training resume. Establish a learning signal before
   ranking recipes. Fix an optimizer/LR/exposure baseline; investigate instability
   before adding feature variants.
2. **Screen two data policies.** Use the same question families and domain weights
   at max effort. A candidate pair is greedy T0 and the proposed vendor-style
   T1/top-p 0.95 policy. If top-p also changes, call it a sampling-policy comparison,
   not an isolated temperature experiment. Record lengths, cutoffs, quality,
   retained yield and cost before training.
3. **Train two matched short data-policy variants if affordable.** Use the six-tap
   control and matching common initialization. Compare against the same fixed
   validation manifest and declared target policy. Very short, underfit runs may
   be inconclusive; generation-only results cannot replace this comparison.
4. **Compare a small feature shortlist.** After choosing a data policy, reuse its
   control result and add the alternative-six and seven-tap models, holding the
   training recipe fixed. Retain or recapture the required tokenwise features.
5. **Reuse the finalist for runtime measurements.** Start with target T0 and T1,
   fixed eight proposals and an explicitly recorded draft sampler. Additional
   runtime controls require their own bounded evaluation allowance.

An illustrative comparative-training count is two data-policy controls plus two
feature alternatives: four short training runs. The selected control is reused.
This is not an approved budget or minimum; engineering checks, repeats and final
confirmation need separate accounting. If learning dynamics need attention,
prioritize a bounded LR check over a feature alternative.

Comparison runs use the approved drafter architecture with bounded training.
Toy examples establish arithmetic and interfaces, not trained feature rankings.
Record held-out learning curves and target verification results, and predeclare
checkpoint selection. Equal budgets alone do not establish adequate training
for every candidate. The ELSI paper's missing training controls leave that
question open for its reported checkpoints too.
[Training-evidence review](elsi-evaluation-review.md#what-supports-training-adequacy)

Sequential selection can miss interactions between data, features, and runtime.
Confirm the chosen combination against the original control under the intended
policy. Describe it as the best measured candidate in this bounded study, not
a global optimum.

## Runtime details that need care

### Target and draft sampling are separate

The exact stochastic verifier uses the actual target distribution `p` and proposal
distribution `q`, after temperature and filters. Sequential Markov corrections
belong in `q`. Changing the draft sampler while supplying stale proposal
probabilities breaks the verification contract. The inspected DeepSpec evaluator
couples target and draft temperatures, so independent controls require verified
integration. [Rejection implementation][rejection] · [DeepSpec evaluator][evaluator]

For target temperature one, compare speculative execution with target-only
temperature one. Do not compare its latency with a temperature-zero baseline
and attribute the difference entirely to drafting. Different target policies can
change answer quality and output length as well as acceptance.

### Fewer verified proposals need not mean fewer input rows

DSpark processes the synthetic input rows together through its expensive
backbone. The backbone layers still execute in sequence. Its lightweight Markov
correction and token sampling then depend on the preceding sampled token.
The latter stage is sequential even though the backbone is parallel across rows.
EAGLE-style drafting instead retains autoregressive dependencies between drafting
steps. [DSpark method][dspark-method] · [Sequential Markov sampling][markov-sampling]

The trained baseline uses eight bidirectional synthetic input rows. A clean
four-versus-eight verification-prefix comparison must preserve those rows and
their computed distribution, then verify the chosen prefix. Changing the model's
input block to four changes its representation and is a different experiment.
[Block mask][block-mask]

Let `B` count synthetic input rows, `D` count proposed tokens, and `K` be
verification length. Our initial contract has `B = D = K = 8`.
The anchor plus seven mask rows predict eight successors. The anchor is not
one of those successors. This differs from DFlash's usual 16-row block with
15 proposed successors. [Approved alignment][model-contract] · [DSpark alignment][dspark-method]

The inspected DeepSpec evaluator computes and samples the full proposed block
before truncating the verification prefix. Reducing `K` in that path preserves
the already-paid backbone, output-head, and sampling costs. It sends the anchor
plus `K` proposals to the verifier, which means `K+1` input rows rather than
`K+1` proposals. [Proposal construction][draft-ops]

Increasing `B` adds row, attention, and output-head work despite parallel execution.
Increasing `K` adds target work even when verification uses one invocation.
These are deductions from the computation, not measured timing for our model.
Neither constant cost nor a linear timing increase follows from the word parallel.

Some upstream code supports truncated proposal paths, but our GLM backend has not
been selected or validated. Do not assume a serving flag preserves the trained
input contract, correct proposal probabilities, bonus handling and state recovery.
[Upstream truncation operations][draft-ops]

Adaptive confidence thresholds can be studied later. The learned `1-TV` confidence
for particular distributions is not automatically calibrated greedy acceptance
probability. Initially keep fixed verification length. [Confidence metrics][metrics]

## Fair comparisons and the meaning of best

Freeze grouped train/validation/final-test identities, domain weights, and
validation masks/anchors. Keep final-test examples untouched during selection.
Record attempted and retained examples, rejection reasons, lengths, and cutoff
rates so a configuration cannot appear better merely because easier examples
survived its filtering.

Declare what is matched: valid supervised exposure, steps, or elapsed compute.
They cannot all be assumed equal. Record them separately, including repeated
visits and position weights. Match common-module initialization where possible.
Use repeats or uncertainty estimates for close results instead of declaring a
winner from noise.

Report at least:

- Accepted draft tokens divided by submitted proposals, with proposal limits and
  any generated-but-unverified rows recorded.
- Verification progress per round, including a target correction/bonus
  only when emitted; treat stopping/caps explicitly.
- Decode throughput, end-to-end latency, time to first token, output lengths,
  cutoffs, and task-appropriate answer-quality checks.
- Domain, response-position and length breakdowns, with uncertainty.

Within each chosen target policy, use target-only decoding with the same model,
reasoning effort, sampler, precision, hardware, concurrency and workload as the
baseline. Highest acceptance alone need not be fastest or cheapest. Cheap
teacher-forced loss and `full_acc` remain diagnostics, not end-to-end acceptance.
[Metric implementation][metrics]

Declare the primary target policy and practical selection criterion before
choosing a winner. If both target temperatures are of interest, report acceleration
within each policy; acceptance alone cannot decide which target behavior best
serves the user's tasks.

## Map ownership and outstanding inputs

- [Define the first dataset and per-turn training contract][data-decision] owns
  source, distribution, history, masks, identities, splits and collection bounds.
- [Choose the training stack and compute setup][stack-decision] owns the runtime,
  numerical baseline and resource limits needed to make training pilots feasible.
- [Select prior code and artifacts for the first experiment][reuse-decision]
  owns adapter/recorder repairs and source reuse choices.
- [Define the broad-capture and ELSI comparison protocol][elsi-decision] owns the
  analysis subset, diagnostic views, shortlist and matched feature runs.
- [Define the first-run protocol and evidence][protocol-decision] owns the staged
  comparison, metrics, stopping rules, confirmation and implementation boundaries.

These follow-up decisions remain open. The data source, pilot/training totals,
hardware/runtime, precision, optimizer recipe, and per-stage spending/time limits
must be settled before execution. This report does not resolve those decisions.

## Verification boundary

Three direct general researchers audited data/cache controls, ELSI comparisons,
and training/runtime pilots. The main session also inspected the pinned generator
and current tracker ownership. No responses, features, training checkpoints, or
GPU measurements were produced; no actual layer set was selected with ELSI.

## Sources

[replay]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/prepare_target_cache.py
[wrapper]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/prepare_data.sh
[teacher-forward]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/models/dflash/core.py#L336-L445
[loss]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/losses/eager.py#L92-L142
[model-contract]: first-drafter-recommendation.md#approved-model-contract
[template]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/chat_template.jinja#L132-L153
[greedy]: https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/sampling_params.py#L615-L620
[target-contract]: ../target-contract.md
[generator]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/generate_train_data.py
[elsi]: https://arxiv.org/abs/2610.12939v1
[elsi-correction]: https://github.com/PhillipChaffee/GLM-5/issues/81#issuecomment-6169823400
[feature-contract]: first-drafter-recommendation.md#broad-capture-and-sixseven-feature-comparisons
[rejection]: https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/v1/sample/rejection_sampler.py#L589-L645
[evaluator]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/dspark/evaluator.py
[block-mask]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/models/dflash/attention.py#L85-L100
[draft-ops]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/dspark/draft_ops.py
[markov-sampling]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/markov_head.py#L55-L90
[dspark-method]: https://arxiv.org/html/2607.05147v1#S3.SS1
[metrics]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/models/dspark/metrics.py
[data-decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4
[stack-decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/5
[reuse-decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/6
[elsi-decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/9
[protocol-decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/7
