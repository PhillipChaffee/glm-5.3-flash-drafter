# How Surfing the Activation Wave tested its layer selections

Reviewed on 2026-10-24 for the [feature-comparison decision][decision].
The paper is *Surfing the Activation Wave: Analyzing the Information and Geometry
of LLM Hidden States for Speculative Decoding*, arXiv:2610.12939v1, submitted
2026-10-09. [Paper][paper] · [Version-pinned source][source]

## Verdict

The authors did more than rank representations: they report training drafter
variants with selected layer sets and evaluating speculative decoding. That
selection, training, and evaluation sequence is useful to adopt.

The evidence does not establish that ELSI consistently finds the best set, that
the small measured gains survive repeated training, or that acceptance gains
produce measured speedups. Results are model-dependent, and the paper does not
validate GLM's mHC representations or our six/seven-feature configuration.

## The experiment sequence

### 1. Capture a small calibration sample

The targets were Qwen3-4B-Instruct-2507 with 36 layers and
Llama-3.1-8B-Instruct with 32. Section 3 describes zero-based transformer-layer
outputs, `L0...L35` and `L0...L31`, shaped tokens by hidden width.

Layer selection used 200 ShareGPT calibration samples. The paper does not give
their IDs, total token count, sequence caps, prompt/response masks, or generation
settings. Actual capture hooks, hidden-state tuple offsets, and final-normalization
handling are not described. [Sections 3 and 4.2][methods]

The shared source name does not establish the calibration sample's relationship
to training or validation, and no overlap/decontamination manifest is provided.
These are disclosure limits, not evidence that evaluation examples leaked.

### 2. Select and aggregate token representations

The stated preprocessing is:

1. Calculate predictive token entropy, a measure of uncertainty in next-token
   probabilities.
2. Keep the highest-entropy 30% of token positions, using `rho=0.3`.
3. Partition retained states into non-overlapping blocks of 32 tokens.
4. Average across blocks/samples to obtain a representative `32 x hidden_width`
   matrix for each layer.

The final matrix shape matters. This is not a specification to replace every
block with one vector and assume that is the complete procedure. Remainder
handling and unequal-sample weighting are unspecified. [Sections 4.1–4.2][methods]

Matrix entropy is Shannon entropy in nats of the squared singular values,
normalized by total squared Frobenius norm. CKA uses centered Gram matrices.
Additional row/layer feature normalization is not described.

The preprocessing diagnostic reports reduced cross-prompt entropy variance:
48.4% for early layers, 45.8% for middle layers, and 35.6% for late layers.
Those numbers describe representation statistics, not measured speed gains.
[Section 5.3 and Figure 4][results]

### 3. Search fixed-cardinality layer sets

ELSI, Entropy-based Layer Set Iteration, seeds a beam with high-entropy singleton
layers. It extends sets with additional layers, scores their concatenated
representations, deduplicates sets, and retains high-scoring candidates until
the requested cardinality is reached.

ELSI-C retains entropy-based initialization and scoring, but restricts extensions
using transitions in a conditional CKA similarity matrix. Conditional CKA here
compares representations formed by extending the current set.
[Algorithms 1–2][methods]

The illustrated ELSI beam uses width 10. Complete numerical expansion/pool settings,
total search-candidate counts, and search runtime/hardware are not reported.
Section 5.1 also restricts singleton selection to a high-entropy layer after the
model's midpoint, avoiding Llama's high-entropy initial layer. That is a disclosed
additional heuristic; entropy alone did not settle the singleton choice.

Figure 7 illustrates searches through five features. Actual downstream tables
evaluate one, two, and three features, not trained four-/five-/six-/seven-feature
models. [Appendix B][appendix]

### 4. Train drafter variants for the selected sets

The selected sets in Table 1 are:

| Method / number of features | Qwen layer set | Llama layer set |
| --- | --- | --- |
| EAGLE2 fixed, one | `{35}` | `{31}` |
| ELSI / ELSI-C, one | `{28}` | `{26}` |
| ELSI, two | `{23,35}` | `{22,31}` |
| ELSI-C, two | `{25,35}` | `{25,31}` |
| EAGLE3 fixed, three | `{2,18,33}` | `{2,16,29}` |
| ELSI, three | `{5,23,35}` | `{1,22,31}` |
| ELSI-C, three | `{6,28,35}` | `{1,25,31}` |

There is also a Qwen low-entropy three-feature control, `{0,1,35}`.
[Table 1 and negative control][results]

The paper says all draft models were trained on a distillation dataset generated
using ShareGPT and UltraChat, on eight H100 GPUs. It says a selected set stays
fixed during training and inference, and explicitly describes training the
negative-control model. This supports set-specific trained variants, rather than
merely swapping features into one existing checkpoint. [Sections 5.3 and 5.6][evaluation]

However, fresh initialization versus warm-starting is not reported. Neither are
the complete architecture, per-arm parameter counts, selected training examples,
token exposure, epochs, optimizer/LR, batch size, precision, seeds, or checkpoint
selection rules. Common dataset names and hardware do not establish identical
training conditions.

Tables 2–3 list eight Qwen and seven Llama configurations: 15 reported model/set
arms. This does not prove exactly 15 training launches. Singleton ELSI-C duplicates
ELSI's selected set and does not add a separate evaluation row.

#### What the training step changes

ELSI chooses the context features. Training then fits a drafter that uses those
features to propose tokens. For Qwen's selected set `{5,23,35}`, each selected
state has shape `T x d`, where `T` counts tokens and `d` is hidden width.
Concatenation produces `T x 3d`. The down-projection has shape `3d x d` and
produces conditioning of shape `T x d`. The selected set stays fixed during
training and inference. [Section 3, equations 1–3][methods]

The authors report training functioning EAGLE-style drafters, including the
low-entropy control. They do not describe mock models supplying the acceptance
results. Their training description concerns the drafters, not retraining the
full target models. The complete architecture and component-freezing policy
remain unspecified. [Sections 5.6.1–5.6.2][evaluation]

The 200 ShareGPT calibration samples support feature selection. They do not
establish the size of the separate ShareGPT/UltraChat distillation corpus used
for training. Eight H100s identify hardware, not training duration or per-arm cost.

#### What supports training adequacy

SpecBench results show that the evaluated checkpoints produce useful proposals.
They do not establish that every configuration finished improving or received
an equally adequate optimization budget. The paper provides no training or
validation learning curves, stopping criteria, or checkpoint-readiness threshold.
Entropy and similarity plots describe representations, not training progress.

Unreported training controls do not prove undertraining. We can inspect how the
authors evaluated usefulness, but cannot reconstruct how they decided training
was complete. Our comparisons need the approved drafter architecture, held-out
learning measurements, and an explicit checkpoint-selection rule. Scalar teaching
examples can establish arithmetic or interface behavior, not a final feature ranking.

### 5. Measure speculative decoding

Each reported configuration is evaluated on SpecBench under:

- A 30-node or 60-node draft tree.
- Sampling temperature zero or one.
- Reported `tau`, defined as mean accepted tokens per forward pass.
- Sample-weighted overall category averages.

The displayed tasks include code, extraction, humanities, QA, retrieval-based
answers, roleplay, STEM, summarization, translation, writing, and combined
math/reasoning. Exact example counts and benchmark revisions are not supplied.
Llama's table displays fewer categories, but its overall average includes all
categories. [Tables 2–3][tables]

Tree-node budgets are not the same thing as our eight-token linear proposal
sequence. Bonus/correction-token accounting is not sufficiently explicit to
convert the paper's `tau` into our draft-only acceptance fraction or committed
progress counter.

## What actually improved?

For 30-node trees at temperature zero, the reported overall values are:

| Target | Fixed three-feature EAGLE3 | Three-feature ELSI | Three-feature ELSI-C | Low-entropy triple |
| --- | --- | --- | --- | --- |
| Qwen3-4B-Instruct-2507 | 4.20 | 4.29 | 4.24 | 4.04 |
| Llama-3.1-8B-Instruct | 4.64 | 4.59 | 4.52 | Not reported |

These are the paper's reported `tau` values, not measured tokens per second.
Qwen's selected triples improve modestly; Llama's standard triple wins this
comparison. Higher calibration entropy does not reliably imply higher acceptance.
[Qwen table][table-qwen] · [Llama table][table-llama]

At Qwen's 60-node, temperature-zero setting, one selected feature gives 4.50,
versus 4.48 for the fixed three-feature baseline and 4.57 for the selected
three-feature ELSI set. This motivates testing whether fewer carefully chosen
features can be sufficient. It does not establish a speed advantage, especially
without uncertainty estimates and fully disclosed training controls.

The paper reports no measured latency, tokens/second, or matched target-only
speedup comparison. Its throughput argument rests on acceptance and projection
cost reasoning. Eight H100s describe training resources, not a documented matched
inference-speed experiment.

## Where EAGLE-3's fixed triple comes from

EAGLE-3's authors motivate combining information from several depths. Final-layer
states align closely with the immediate next-token logits, while the drafter
must also predict later tokens. Removing feature regression lets the drafter
use intermediate states. Its learned fusion maps three concatenated states
from width `3d` to `d`. [EAGLE-3 sections 1 and 3.1][eagle-paper]

The released Llama capture path uses the deterministic rule
`{2, N // 2, N - 3}`, where `N` is the number of decoder blocks.
It captures each state before executing the block with that zero-based index.
Define `H0` as the embedding and `Hk` as the raw state after `k` completed blocks.
The captured states are therefore `H2`, `Hfloor(N/2)`, and `H(N-3)`.
[Pinned capture code][eagle-capture]

For a 32-block model, the completed-block counts are `{2,16,29}`.
Those states follow zero-based blocks `{1,15,28}`. These are different from
the outputs of zero-based blocks `{2,16,29}`. The same integer labels alone
do not prove matching extraction between EAGLE-3 and the ELSI study.
The ELSI capture implementation remains unverified, so this is not an indexing-bug finding.

### Full hidden-state tuples and selected tuples differ

The inspected standard Hugging Face Llama tuple has `N+1` entries.
Entry zero is the embedding. For `1 <= k < N`, entry `k` is `Hk`.
Entry `N` is the final normalized state, `norm(HN)`. Raw `HN` is not separately
stored in that tuple. Its `[-3]` entry is `H(N-2)`, whereas the EAGLE upper
capture `H(N-3)` corresponds to `[-4]`. [Pinned standard collection][hf-llama-states]

EAGLE's modified model returns an already-filtered collection of the three
selected states. If `output_hidden_states=True`, that path appends the final
normalized state as a fourth entry. It does not restore the full standard tuple.
The training consumer's entries `[0]`, `[1]`, and `[2]` refer to the three
selected states, not the first three target blocks.
[Capture and final normalization][eagle-capture] · [Training consumer][eagle-training]

The inspected vLLM default uses the same completed-block counts. Its Llama path
records a completed block under `idx+1`, and its helper combines hidden and
residual contributions. A requested final boundary is before model-level
normalization. This differs from the standard tuple's normalized final entry.
[Default counts][vllm-eagle-counts] · [Runtime capture][vllm-eagle-capture] ·
[Residual reconstruction][vllm-eagle-residual]

### What the published rationale establishes

The original fusion ablation supports using multiple depths over the reported
top-feature-only control. It does not compare every possible triple or prove
that three features are optimal. The paper does not explain the exact endpoint
offsets. [EAGLE-3 Table 2][eagle-ablation]

The release commit and checked maintainer discussion identify the selector but
give no further rationale for its constants. Calling the released rule a
positional heuristic describes its operation. It does not establish that the
authors drew the indices randomly or disclose their historical selection process.
[Release][eagle-release] · [Selector discussion][eagle-discussion]

Our five-layer drafter depth and six-feature control are separate design choices.
Neither EAGLE-3 nor this ELSI study establishes universal capture points for the
45-block GLM/mHC target. The existing control remains the comparison baseline.

## What was good, and what should we strengthen?

### Useful parts to adopt

- Shortlist with a relatively small representation-analysis sample, then test
  actual trained drafters.
- Keep layer sets fixed during each model's training and evaluation.
- Compare against standard positional choices and test more than one feature count.
- Use a low-scoring negative control to test whether the proxy relates to the
  downstream task at all.
- Evaluate multiple target families, workload categories, temperatures and tree
  sizes, and report the target where the proposed method does not win.

### Important limitations

- Small gains lack reported training-seed repeats, evaluation-repeat counts,
  confidence intervals or other uncertainty estimates. Four evaluation settings
  are not four independent training replications.
- Training controls are incompletely specified. Equal source names do not prove
  matched data, initialization, exposure, or checkpoint selection.
- No trained random-set baseline or broad proxy-versus-acceptance correlation
  study shows that the entropy winner reliably finds the best downstream set.
- Downstream sensitivity to the 30% filter, pooling size 32, and normalization
  is not established. Relative scaling of concatenated layer blocks can affect
  their entropy ranking.
- No measured runtime gain follows directly from an acceptance increase; fewer
  feature inputs also change projection size and cost.
- No GLM hybrid/mHC model or our six-/seven-feature architecture was evaluated.
- No sample manifests, sufficient development/final-test separation record,
  author ELSI implementation, run manifests, or checkpoint release was located
  through the reviewed paper, author pages, and public searches. That is a
  reproducibility limit, not proof of absent controls or test leakage.

A small reporting inconsistency is also visible: the prose calls the negative
control consistently lowest, but EAGLE2 is below it in the overall Qwen rows.
Lowest among the three-feature configurations is supported. This does not by
itself invalidate the selection method.

Our historical surrogate ELSI-C, strict-union, pooling and numerical corrections
belong to our own implementation record. The paper's algorithms already specify
set unions and conditional CKA. Those historical fixes are not evidence of
author bugs. [Our correction record][our-corrections]

## How we should adapt it

1. Use a bounded, representative training-analysis subset, with explicit masks,
   feature identities, normalization and pooling. Record how max-reasoning data
   and any generation-policy variants enter it.
2. Freeze a small shortlist. Include our known six-feature control; consider a
   count-matched random control if it fits the budget, rather than automatically
   adding every candidate. Candidate counts remain a separate choice.
3. Train comparable variants with declared exposure and shared-module initial
   tensors. Moving from six to seven 4,096-wide features adds 16,777,216 projection
   weights; count comparisons are also capacity/cost comparisons.
4. Use validation for configuration decisions and keep a final test untouched.
   Report every shortlisted outcome, including inconclusive or negative results.
5. Measure paired acceptance differences, uncertainty for close results, and actual
   latency/throughput against target-only decoding under matched conditions.
6. Validate GLM capture and serving parity first. Our `Mk` means the raw mean
   after zero-based block `k-1`; raw `M45` differs from normalized `R45`.
   Do not copy the paper's layer numbers or undocumented capture conventions.

This adapts a useful experimental sequence. It does not claim an exact reproduction
or make six/seven-feature winners known in advance. The source review did not run
ELSI or train/evaluate any model.

## Sources

[decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/9
[paper]: https://arxiv.org/abs/2610.12939v1
[source]: https://arxiv.org/src/2610.12939v1
[methods]: https://arxiv.org/pdf/2610.12939v1#page=3
[results]: https://arxiv.org/pdf/2610.12939v1#page=5
[evaluation]: https://arxiv.org/pdf/2610.12939v1#page=6
[tables]: https://arxiv.org/pdf/2610.12939v1#page=8
[table-qwen]: https://arxiv.org/pdf/2610.12939v1#page=8
[table-llama]: https://arxiv.org/pdf/2610.12939v1#page=9
[appendix]: https://arxiv.org/pdf/2610.12939v1#page=12
[eagle-paper]: https://arxiv.org/html/2503.01840v3#S3.SS1
[eagle-capture]: https://github.com/SafeAILab/EAGLE/blob/91ae5f2ffa44a6e2cf50b7a1d19d899c7bbd5817/eagle/model/modeling_llama_kv.py#L1132-L1183
[hf-llama-states]: https://github.com/huggingface/transformers/blob/bc598c00db37d1fbb1551723873d37e238c3ede7/src/transformers/models/llama/modeling_llama.py#L924-L968
[eagle-training]: https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/traineagle3/cnets.py#L713-L720
[vllm-eagle-counts]: https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/model_executor/models/interfaces.py#L1751-L1772
[vllm-eagle-capture]: https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/model_executor/models/llama.py#L427-L452
[vllm-eagle-residual]: https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/model_executor/models/interfaces.py#L1640-L1649
[eagle-ablation]: https://arxiv.org/html/2503.01840v3#S4.T2
[eagle-release]: https://github.com/SafeAILab/EAGLE/commit/f2f2366485f092f9d0ffb0bc0c6bd174e69083bf
[eagle-discussion]: https://github.com/SafeAILab/EAGLE/issues/213#issuecomment-2829591857
[our-corrections]: https://github.com/PhillipChaffee/GLM-5/issues/81#issuecomment-6169823400
