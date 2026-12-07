# Teaching notes

## 2026-10-24

- The user explicitly requested more explanation, code examples, and better visuals.
- Four mHC streams and the nonnegative/unit-sum matrix constraint remain unclear to them.
- They know queries, keys, and values approximately, but not the head-count distinction.
- Clarify gated **SiLU** versus **ELSI-C**, and **position weighting** versus numerical precision.
- Keep each explanation grounded in a concrete numerical example before adding terminology.
- Explanations and retrieval questions have been provided; do not record mastery without feedback.
- The scalar toy, matrix invariants, RoPE frequencies, shared-KV example, and loss arithmetic
  were executed successfully. These were not model runs.
- The corrected Excalidraw matrix checkpoint is `fe86f8a4f24c44c8a1`;
  the four-stream update diagram checkpoint is `0627795f5de8494888`.

## Baseline approval later in the same session

The user approved the complete restated first-run baseline: "This sounds good to me."
The selected contract is in `../research/first-drafter-recommendation.md`.
This approval does not establish mastery of every concept or validate model behavior.

## Session close-out

The configuration reference now lives at `guides/drafter-config.html` rather than
`reference/drafter-config.html`, keeping it inside first-party search and checks.
The lesson and repository README link to the current location.

## Target replay and pilot terminology

- The user correctly described generating tokens and capturing states together.
  Explain that offline replay is a second valid route, proposed because hosted
  generation returns text without the internal features we need.
- Show the actual replay input: that assistant turn's full recorded prefix,
  reasoning and answer. Explain causality and the state-after-A/predict-B shift.
- Define every control before discussing its benefits or cost. The previous
  controls table assumed too much terminology, including top-p and warmup.
- Use one numerical verification example: eight submitted tokens, three accepted,
  one target correction, four output tokens. Distinguish tokens from blocks and
  target-feature candidate sets.
- The user asked for the actual ELSI paper process and a critical assessment.
  The review distinguishes documented experiments, missing controls, and our
  historical implementation bugs; it does not claim those bugs belong to the authors.
- The replay lesson and control/metric guide provide explanations and recall
  checks. The later feedback below supersedes the earlier unconfirmed status.

### Presentation

- The existing P/A/B/C replay and 60/25/10/5 top-p illustrations remain.
- The content pass adds purposes, endpoints, source links, and runnable examples.
  Existing pages retain their paths. New examples use per-topic folders.
- The shared stylesheet serves all three pages. Scroll regions make wide tables
  accessible by keyboard on narrow screens.
- Chromium renders were inspected at 1280 × 900 and 390 × 844. Long teacher
  readout and loss calculations were split so their results fit the narrow view.
  Disclosures open and close with Enter. Wide tables and code panels accept
  keyboard scrolling without horizontal overflow of the page.
- The new stage map uses the existing step panels. Its purpose and result remain
  visible together on narrow screens.
- The configuration loss example adds illustrative confidence 0.7 to the existing
  probability pair. This supplies the missing input for a complete combined loss.
- Render inspection checks presentation. The revised presentation awaits user feedback.

### Mechanics

- The user reports understanding target replay, causal visibility, and top-p mechanics.
  The transcript's "Roppy" means replay. It does not establish understanding of RoPE.
- The glossary distinguishes raw teacher state `M45` from teacher state
  `R45 = target_norm(M45)`. The frozen target final norm applies exactly once.
- The named example outputs distinguish attention scores, attention weights,
  weighted-value results, and the attention output after its output projection.
- Recall questions remain optional checks. This feedback does not establish mastery
  or long-term retention, and it does not establish acceptance-metric understanding.

### Purpose and next questions

- The user correctly described capturing states during generation. Replay provides
  a second route when response generation does not expose the needed states.
- Current questions concern stage placement, epochs, the optimizer, and actual
  paper training procedures. The pilot guide now maps controls to stages and
  defines epochs and optimizer updates.
- The first content pass left detailed paper-training explanations for research
  integration. The following record covers that integration.

## Research integration on 2026-10-24

### Integrated presentation

- Keep the approved P/A/B/C replay and 60/25/10/5 top-p illustrations.
- The guide now has direct navigation to collection time, responses and epochs,
  optimizer updates, warmup and batch, parallel drafting, and the two papers.
- The SGD example follows one input, parameter vector, numeric target, and learning
  rate through prediction, loss, gradients, update, and the resulting loss.
- The feature example carries the same two token positions through three input
  matrices, concatenation, and a context projection with stated fixed coefficients.
- These additions use the existing visual components and topic-local Python files.
  Their presentation still needs learner feedback.
- The integration renders were inspected at 1280 × 900 and 390 × 844. Narrow-screen
  review led to wrapped SGD update vectors and a shorter quota-table heading.

### Mechanics covered

- One replay invocation can expose all block outputs for a fitting sequence or
  batch. All 45 blocks execute even when fewer means are retained.
- The Target replay definition allows capture without vocabulary predictions.
  Teacher logits still require the frozen output head later during training.
- Top-p selects next-token vocabulary candidates. It does not choose cached
  layers or the high-entropy token positions used for ELSI analysis.
- Twenty saved responses give sixty example visits over three epochs or two
  hundred over ten epochs. These counts do not determine supervised training exposure.
- The optimizer's update rule is programmed. The exact SGD example changes
  parameters `[0.5, 0.25]` to `[0.65, 0.175]` and loss `0.28125` to `0.0703125`.
- Effective batch size counts local examples, accumulation passes, and
  data-parallel workers. It does not count every GPU that partitions a model.
- DSpark's parallel backbone differs from its sequential correction and sampling.
  Shortening verification can retain the full eight-row backbone cost.
- ELSI chooses features for trained drafter variants. EAGLE-3's low/middle/high
  offsets are deterministic, but their optimality is not established.

### Purpose and evidence limits

- The user reports understanding replay and top-p mechanics. The new explanations
  do not establish understanding of the remaining questions or mastery.
- Munito time estimates use documented base rates and explicit assumptions.
  Free eligibility, available capacity, and mean max-effort response length remain unknown.
- The 50-request/250,000-output-token measurement proposal remains unapproved.
  It is separate from the training-corpus size.
- Activation Wave reports functioning trained drafters and a low-entropy control.
  Missing training details do not prove undertraining or that all variants finished improving.
- The SGD numbers, batch example, and projection matrix are teaching choices.
  The approved model/feature/loss contract remains the reference for an actual run.
- Feedback is still needed on stage placement, optimizer reasoning, warmup,
  verification cost, and the distinction between reported paper results and missing evidence.

## Decision-review format

The full controls table did not give the user enough explanation to make decisions.
They requested four decisions per turn, with conceptual and technical explanations,
alternatives, trade-offs, and a recommendation for each.
Wait for their questions or explicit choices before presenting the next four.

The user selected OpenPerfectBlend and English-first requests in the first round.
They proposed lowering chat/instructions to 10%, with 40% code, 30% maths, and 20% STEM.
They favor multi-turn conversations and asked for source-format and drafter-training
evidence before settling the conversation policy. Their intuition concerns matching
interactive use, not a claim that a controlled training comparison already proves an advantage.

After the research review, the user approved the mixture and mixed conversation
shape with "Yes, this all sounds good."
The approved recipe includes sequential fresh replies, per-turn current-response
supervision, and stopping at a valid prefix when a follow-up no longer fits.
This records a design choice, not demonstrated mastery or measured performance.
