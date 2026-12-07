# Dataset controls 5–8: generation, history, variants, and mixture

These four controls define which training examples we collect and how we count
them. The user selected control 5: temperature one with top-p 0.95, without a
temperature-zero comparison. Control 7 is also approved: one regenerated version
per source conversation. The user also selected retained earlier reasoning and
response-counted pilot mixtures. Full-corpus collection and weighting remain open.
No collection, training, or spending is approved by these choices.

The target model is the model we want to accelerate. It stays frozen: we do not
train it. The drafter proposes tokens for that target to check. A token is a unit
in the model's vocabulary. These decisions change the drafter's training data,
not the target's learned behavior.

We already selected OpenPerfectBlend, English-first requests, and a task mixture
of 40% code, 30% maths, 20% other STEM, and 10% chat/instructions. We also selected
coherent multi-turn conversations alongside useful single-turn requests. Each
training record contains one fresh assistant response with its exact input.
Only that current response receives training supervision.
[Approved first round][approval]

The four questions are:

- Control 5: How does the target select tokens for the saved responses?
- Control 6: Which earlier reasoning remains visible during later turns?
- Control 7: How many regenerated versions do we collect?
- Control 8: What does one unit of the task mixture mean?

## 5. Response-generation sampling policy

### Conceptual view: choosing a continuation

This control chooses how the target continues a response. Temperature zero
selects the highest-scoring next token. This is greedy decoding: choose the
leading option at each step.

Temperature one allows sampling among possible next tokens. Top-p 0.95 restricts
that sampling to a set containing at least 95% of the model's probability.
The model still chooses one token at a time.

The conceptual choice is how to cover the target's possible continuations.
Greedy collection follows the highest-scoring continuation at each step.
Sampled collection can visit other continuations, including different code or
reasoning paths. Neither setting guarantees the best eventual answer.

### Technical view: sampling and saved histories

Logits are model scores for possible next tokens. Softmax converts scores into
probabilities. For positive temperatures, the sampler scales logits before
softmax:

```text
probabilities = softmax(logits / temperature)
```

At temperature one, this scaling leaves the scores unchanged. The top-p filter
then keeps the smallest highest-probability set that reaches the threshold.
It rescales the retained probabilities to sum to one, then samples one token.
Temperature zero uses a separate greedy path, not division by zero.
[Sampling implementation][sampling] · [Top-p implementation][top-p]

Reuse the [existing top-p example][top-p-example]: token labels A/B/C/D have
probabilities 60%, 25%, 10%, and 5%. These are teaching numbers, not GLM
measurements. At top-p 0.95, A/B/C remain eligible and D is excluded.
Greedy decoding instead selects A.

The selected token becomes part of the next input. Once two policies select
different tokens, their later inputs and predictions can differ. At an identical
input, changing only the sampler does not change the target's raw logits.

This matters across conversation turns too. Both policies start with the same
source user requests. Each policy generates its own assistant history:

```text
Temperature-zero history:
U1 -> R1_zero
U1, R1_zero, U2 -> R2_zero

Temperature-one history:
U1 -> R1_one
U1, R1_one, U2 -> R2_one
```

Here, U1 is the first user request and U2 is its source follow-up. The R labels
denote fresh assistant replies. Later inputs can differ even though the source
user requests match. Each history must independently pass the approved follow-up
compatibility rule.

Loss is the objective the drafter learns to reduce. Teacher probabilities are
the target's next-token probabilities. Data-generation sampling and the training
loss are separate.

Target replay processes saved tokens without sampling replacements. Our approved
loss uses untempered teacher probabilities. It does not apply the collection
sampler's temperature or top-p filter to those probabilities.

The teacher-argmax part of the loss teaches the replay target's leading token.
It does not automatically label the saved sampled token as the correct choice.
Other loss terms teach probability matching and confidence. Here, confidence
estimates how much probability the target and drafter share. It does not measure
whether an answer is factually correct. Different saved histories still give
different training examples.
[Approved loss contract][loss-contract]

### Sampling-policy trade-offs

Temperature-zero collection matches greedy continuation behavior at the inputs
it visits. It removes deliberate sampling randomness. However, it does not
explore alternative sampled continuations of each input.

Temperature-one/top-p-0.95 collection can cover additional continuation paths.
It follows the pinned target's published generation configuration. That is a
reason to test it, not proof that it trains the better drafter.
[Pinned generation configuration][generation-config]

A two-policy comparison requires additional responses and matching target
features. Measuring which data trains the better drafter also requires trained
comparisons. A generation-only pilot can measure lengths, usable examples, and
collection cost, but cannot establish the better trained drafter.
[Pilot distinctions][pilot-distinctions]

### How to choose the sampling policy

If you want to preserve the existing baseline, choose temperature zero alone.
That preserves the last approved generation policy. It leaves the benefit of
sampled training data unanswered.

If you prefer the published sampling configuration without a comparison, select
temperature one/top-p 0.95 alone. It avoids collecting a second policy's dataset.
It leaves the temperature-zero training alternative untested.

If you want to learn whether the sampling policy matters, compare the two.
The earlier recommendation was a bounded comparison between the two policies.
The user instead selected temperature one/top-p 0.95 alone. The comparison remains
an unselected alternative, not part of the current collection plan.

Call this a sampling-policy comparison, rather than an isolated temperature test.
The policies differ in sampling behavior and top-p filtering. Hold reasoning
effort at max and keep the approved loss unchanged.

Use the same source conversations, then report which turns each policy retains.
Matching source requests does not guarantee equal response counts or token counts.
Choose request limits and training allowances separately before execution.

## 6. Earlier reasoning history

### Conceptual view: carrying earlier reasoning forward

Reasoning history is reasoning from earlier replies in a later input. This
control chooses whether the target can read that earlier reasoning when answering
a follow-up. It does not choose whether the new reply uses reasoning.

With `clear_thinking=true`, later inputs keep earlier visible answers but omit
earlier reasoning. With `clear_thinking=false`, the template can retain supplied
earlier reasoning. Each new reply still uses the approved max effort.

Think of the difference as keeping the answer versus keeping the answer and
its working notes. Working notes can contain useful details absent from the
answer. They also make the next input longer.

### Technical view: what the chat template clears

The chat template converts structured messages into the model's input text.
The pinned GLM template reads reasoning from `reasoning_content` or inline
thinking text. Its `clear_thinking` value defaults to false.
[Pinned template][template]

For our plain-text user/assistant conversations, true clears reasoning from
assistant messages before the last user message. The template emits empty
`<think></think>` markers in those positions. Earlier answer text remains.
An assistant response after the last user message retains its supplied reasoning.

Consider one response followed by a user follow-up. The following sketch omits
system text and template markers. It shows message content, not exact token IDs:

```text
Saved first response:
U1 -> R1_reasoning + R1_answer

Input for the second response, clear_thinking=true:
U1, R1_answer, U2

Input for the second response, clear_thinking=false:
U1, R1_reasoning + R1_answer, U2
```

Clearing later history does not require deleting the first response's reasoning
from its own training record. We can save that complete response while omitting
its reasoning from later inputs. These are different records with different
purposes.

This is why one final conversation render is insufficient. With clearing enabled,
that render can omit reasoning needed by earlier per-turn records. Preserve each
response with the exact input used to generate it.
[Per-turn recording evidence][history-evidence]

Changing this policy changes model input, not just what the interface displays.
Generation, saved inputs, target replay, and evaluation must agree. A hosted
provider accepting a field does not prove that it applies the requested template
behavior. Provider qualification remains open.

### Reasoning-history trade-offs

Clearing reasoning reduces later input length when earlier reasoning exists.
It also removes details that appear only in that reasoning. A later response
cannot use those omitted details from its input.

Retaining reasoning preserves those intermediate details. It increases input
length and changes what the target conditions on. It can also preserve earlier
mistakes within that reasoning, rather than only the final answers.

Neither choice changes anything when there is no earlier reasoning to clear.
A single-turn test therefore cannot establish this control's multi-turn behavior.
Nor does a shorter input establish higher drafter acceptance or measured speed.

### How to choose the reasoning-history policy

The pinned model card recommends `clear_thinking=true` for chat. Current hosted
guidance instead distinguishes general chat from coding and agent workflows.
That distinction replaces the earlier blanket recommendation to clear history.
[Pinned model guidance][model-guidance]

The current Z.ai Flash guide recommends false. Its standard API defaults to
true, while its Coding Plan preserves earlier reasoning by default. Together's
GLM-5.3/Flash guide recommends false for coding agents. Munito's effective
history behavior remains unverified.
[Current provider evidence][history-deployment]

The selected value is false for the intended coding and multi-turn use.
The user approved retaining earlier reasoning to match that deployment behavior.
The selected provider must support the chosen history contract.

Under either choice, save each response's complete reasoning in its own record.
Keep max effort for every new response. Do not interpret history clearing as
low-effort generation or as permission to discard the original response.

## 7. Response variants

### Conceptual view: breadth versus repeated generations

A response variant is another generated reply to the same complete input.
Different variants can contain identical text. This control concerns new
generation, not repeated training on an existing record.

The choice balances more distinct requests against more continuations of the
same request. More variants can explore alternative responses. At a fixed
collection budget, they leave less capacity for other requests.

The approved choice applies to whole regenerated conversations. Generate one
complete history per source conversation at temperature one/top-p 0.95.
At every retained turn, generate one fresh reply for that history.

### Technical view: counting separate conversation histories

Suppose one source conversation has three usable assistant turns. Assume all
turns finish successfully, with no retries or rejected follow-ups. The request
counts are then:

```text
One policy, one regenerated history:
3 turns × 1 history = 3 response-generation requests

Two policies, one regenerated history per policy:
3 turns × 2 histories = 6 response-generation requests

Two policies, two regenerated histories per policy:
3 turns × 4 histories = 12 response-generation requests
```

These are illustrative counts, not an approved collection allowance. They count
generation requests, not target-replay or training operations. Actual token costs
depend on each input and response length.

Once two earlier replies differ, their later replies use different complete
inputs. Keep each later reply attached to the history that produced it.
Do not combine replies from incompatible histories into one training record.
The approved follow-up compatibility rule applies separately to every history.

For the later split design, keep related turns and variants together. Otherwise,
a version of a training conversation can reappear in held-out evaluation.
The exact split policy remains a separate decision.

Temperature one does not automatically request multiple responses. That needs
additional requests or an explicitly supported response-count control. Munito's
support for `n > 1` remains unverified, so the plan cannot rely on it.
[Response-count evidence][response-counts]

An epoch is one pass through the declared training dataset. More epochs revisit
saved examples. They do not create fresh responses or additional continuation
paths. Compatible saved target features can support those repeated visits.
[Existing response and epoch example][response-counts]

### Response-variant trade-offs

One regenerated history per policy favors coverage of more distinct source
conversations. It also limits the number of histories needing compatibility
review. The cost is fewer repeated samples of each initial request.

Additional histories can expose alternative solutions and later conversation
paths. They also require more generation, matching target features, and storage.
The histories remain related examples, not independent new questions.

Under identical model computations, repeated greedy generation from the same
input selects the same tokens. Repeating temperature-zero requests therefore
does not guarantee new content. Sampled responses can also repeat.

### How to choose the number of variants

The user approved one regenerated history per source conversation. All responses
use the selected temperature one/top-p 0.95 policy. This favors coverage of
distinct conversations before repeated samples of the same conversation.

If you specifically want to study variation within the same requests, collect
additional histories. Make that a separate, capped experiment with an explicit
question. Do not use extra variants merely to increase the headline record count.

This choice does not imply one reply for the entire conversation. Every retained
user turn still receives a fresh assistant reply. The earlier multi-policy
illustrations explain counting only; a second sampling policy was not selected.

## 8. Counting unit for the task mixture

### Conceptual view: what the percentages count

A data mixture states the relative shares of groups. The percentages are
incomplete until we name what we count. Conversations, assistant responses,
and tokens are different units.

The approved percentages are 40/30/20/10. This control decides what those
percentages describe. It does not reopen the task categories or their shares.

The full training total remains open. Choosing a counting unit does not choose
a small corpus or rule out full OpenPerfectBlend. The source's existing mixture
does not automatically match our desired proportions, regardless of corpus size.

The conceptual question is what receives a share of the dataset. Conversation
counting allocates source conversations. Response counting allocates per-turn
training examples. Token counting allocates text volume under a declared
token-counting rule.

### Technical view: counting training examples

Our selected training unit is one assistant response with its exact input.
A supervision mask selects the prediction positions that contribute to loss.
The preceding conversation remains context without receiving supervision in that
current-response record.
[Approved per-turn structure][per-turn]

Consider an illustrative total of 100 retained response examples. Applying the
approved percentages to responses gives:

| Task category | Retained response examples |
| --- | --- |
| Code | 40 |
| Maths | 30 |
| Other STEM | 20 |
| Chat/instructions | 10 |

The total of 100 explains the percentages. It is not a selected dataset size.
The exact task-classification procedure still needs a decision.

Longer conversations can supply several response examples. One three-turn coding
conversation supplies three coding examples if all turns remain eligible. Counting
that conversation once is different from counting its three responses.

For example, pair that conversation with one single-turn chat conversation.
The pair is half coding by conversation count, but three-quarters coding by
response count. These are different descriptions of the same illustrative data.

Response shares do not imply equal token shares. If maths responses are longer,
30% of response examples can contain more than 30% of supervised tokens.
Earlier context tokens also consume replay computation, even though the
current-response mask excludes them from supervision.

Training exposure counts supervised prediction occurrences, including repeated
visits. It depends on supervision masks, selected prediction positions, and
training repetition. Dataset response shares alone do not fix that exposure.
[Exposure accounting][exposure]

### Mixture-counting trade-offs

Counting conversations makes source selection easy to describe. However, longer
conversations contribute more per-turn examples. A desired conversation share
therefore does not establish the same response share.

Counting responses matches the approved training-record unit. It makes the
category allocation interpretable at that unit. It does not equalize response
lengths or guarantee matching training exposure.

Counting tokens can control text volume more directly. However, the recipe must
say whether it counts outputs, supervised tokens, or some other token set.
That choice can change how many requests each category contributes. It also
needs a rule for meeting quotas without silently truncating useful examples.

### How to choose the counting unit

The user approved counting retained assistant responses for the pilot mixtures.
This matches the selected per-turn training records. Report conversation counts
and token shares separately. Their approval does not settle full-corpus weighting.

If you instead want the percentages to describe supervised text volume, count
supervised tokens under a declared rule. That is a different dataset contract.
Do not assume that response counting achieves it automatically.

Apply response quotas after eligibility and compatibility checks. Rejected
responses and failed requests still consume resources, but they are not retained
training examples. Record those costs separately.

For a two-policy comparison, report the mixture separately for each policy.
A combined mixture can hide different category shares between the two datasets.
The exact matching procedure remains open when the policies retain different turns.

## How the four choices fit together

Control 5 chooses which continuations we generate. Control 6 chooses the earlier
reasoning available while generating later turns. Control 7 chooses how many
separate regenerated histories we collect. Control 8 chooses how we count the
resulting eligible training records.

The selected generation policy is temperature one/top-p 0.95, with one regenerated
history per source conversation. Retained earlier reasoning and response-counted
pilot mixtures are also selected. Full-corpus collection and weighting remain open.
Each current response retains its own complete reasoning. Max effort and the
approved loss remain unchanged.

This combination is a selected planning direction, not a proven best recipe. Generation
checks can establish collection behavior and cost. Trained comparisons are
needed to measure effects on draft-token acceptance and speed. Request limits,
training allowances, and provider qualification remain separate decisions.

## Evidence limits

The report uses the pinned GLM configuration, model guidance, and chat template.
It also uses the approved loss contract and the existing conversation research.
The numerical examples explain mechanisms rather than report measured model behavior.

The target's published settings support a candidate policy, not a claim of
superior drafter performance. Source inspection establishes the template's
written rules, not provider adherence or token-level agreement. No provider
generation, feature capture, training, or GPU comparison ran for this report.

[approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6396369039
[sampling]: https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/sampling_params.py#L615-L620
[top-p]: https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/v1/sample/ops/topk_topp_sampler.py#L545-L565
[top-p-example]: ../learning/guides/pilot-controls-and-metrics.html#top-p
[loss-contract]: first-drafter-recommendation.md#approved-loss-contract
[generation-config]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/generation_config.json
[pilot-distinctions]: configuration-pilot-plan.md#the-most-important-distinction
[template]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/chat_template.jinja#L132-L156
[history-evidence]: openperfectblend-conversation-policy.md#reasoning-history-needs-an-explicit-glm-policy
[history-deployment]: hosted-provider-qualification.md#reasoning-history-guidance-checked-on-2026-10-25
[model-guidance]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/README.md#L43-L46
[response-counts]: ../learning/guides/pilot-controls-and-metrics.html#responses-epochs
[per-turn]: openperfectblend-conversation-policy.md#multi-turn-context-and-per-turn-supervision-are-compatible
[exposure]: configuration-pilot-plan.md#fair-comparisons-and-the-meaning-of-best
