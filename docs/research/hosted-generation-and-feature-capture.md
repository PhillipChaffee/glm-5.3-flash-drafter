# Hosted response generation and target feature capture

Source review on 2026-10-24 for the [dataset decision][decision].
The user [approved max effort][max-choice] for fresh responses and initial
target evaluation, using one baseline rather than an effort-comparison pilot.
The user later supplied Munito, OrcaRouter, and OpenCode Go for
[provider qualification](hosted-provider-qualification.md) and selected
temperature zero. No provider inference has been tested.

## What a hosted endpoint can cover

A hosted chat endpoint can generate the text corpus, including the model's full
reasoning and answer. The approved drafter also needs internal target features,
which ordinary chat responses do not contain. Those require a later target-backed
capture job or a provider that supports a custom feature export.

| Phase | Where it can run | Target access required |
| --- | --- | --- |
| Prompt selection, splitting, formatting, tokenization, and mask checks | Local CPU | Pinned tokenizer/template; no target weights |
| Fresh max-effort response generation | Suitable free or paid hosted endpoint | Complete generation output and documented controls |
| Target replay and feature capture | Bounded GPU batch job, or custom provider export | Target weights and intermediate-state access |
| Offline drafter training | Training compute after capture | Cached features and copied frozen target embedding, output head, and teacher norm |
| Real speculative acceptance and speed evaluation | Controlled target-plus-drafter backend | Custom drafter integration, live target features, verification, and state recovery |

DeepSpec separates response regeneration, feature extraction, and cache-backed
training. A public server does not need to remain online for offline training.
These are source-backed pipeline boundaries, not a validated GLM runtime or a
measured cost estimate. [DeepSpec data pipeline][deepspec-data]

## Responses can be generated remotely and replayed later

Once complete sequences are saved, target replay supplies their tokens to the
frozen model and computes its internal states along those tokens. This is
teacher forcing: it does not ask the model to generate each response again.
DeepSpec's extractor forwards saved token IDs with capture hooks and stores
features, teacher states, and masks. [Cache extraction][cache-forward] ·
[Cache payload][cache-payload]

One forward pass can expose states from every block for every position in a
supplied sequence or batch that fits. The extractor does not need to wait for
successive token choices. A corpus still needs multiple batches, and long
sequences can require chunks with correctly preserved inference state.
[Capture call][cache-forward] · [Batch loop][capture-batches]

The blocks themselves execute in sequence. GLM still runs all 45 text blocks,
including attention and recurrent computations, to obtain the approved raw
teacher state. Saving fewer context features does not skip target blocks.
Replay speed relative to generation remains unmeasured.
[Pinned text backbone][glm-text-forward]

For our approved six-feature control, the cache holds completed raw stream means
`M20,M28,M32,M36,M40,M44`, plus the separate raw teacher state `M45`, token IDs,
and masks. Training applies the copied frozen final norm once to reconstruct the
teacher state, then applies the output head. The full target decoders need not remain loaded for
every training step. [Approved contract][approved-contract]

DeepSpec copies frozen embeddings and output-head parameters, then deletes the
target model. Its current startup still loads that target on CPU; exporting the
required frozen tensors during capture is the integration option for avoiding
that later full-target load. Our GLM contract also requires the teacher norm.
[Trainer startup][trainer-startup]

This split can avoid renting target-capable hardware for corpus generation or
for the entire drafter-training run. It does not remove the capture and evaluation
jobs. A cooperative host could run those jobs; owning the hardware or operating
an always-on endpoint is not required.

## Producing states and retaining states have different costs

Completed-block states arise during the forward pass. Retaining them adds memory,
transfer, and storage costs. Taking the mean of four streams also requires a
reduction. Broad capture on an analysis subset does not require retaining all
45 means for the full training corpus.
[Approved capture scope][feature-contract]

The following raw payloads assume width 4,096 and two bytes per stored element:

| Retained representation at each position | Calculation | Bytes per position |
| --- | --- | --- |
| Six context means plus raw teacher state M45 | `7 * 4096 * 2` | 57,344 |
| All 45 completed-block means | `45 * 4096 * 2` | 368,640 |
| All four streams at all 45 completed blocks | `45 * 4 * 4096 * 2` | 1,474,560 |

These are arithmetic illustrations, not peak-memory or price estimates. They
exclude model weights, temporary tensors, inference state, padding, and metadata.
Storage precision and layout remain unchosen. The dimensions come from the
[pinned target configuration][glm-config].

The inspected text backbone returns hidden representations without applying
the vocabulary head. The generation wrapper applies that head separately.
A capture implementation can therefore avoid vocabulary-wide logits during
replay and reconstruct them later where training needs teacher probabilities.
[Text backbone][glm-text-forward] · [Generation wrapper][glm-output-head]

Capture raw M45 from completed block 44, before the final normalization. The
returned final hidden state is already normalized. The default output collector
also replaces its last hidden-state entry with that normalized result.
Applying the norm again to that entry violates the single-normalization contract.
[Final readout][glm-forward] · [Output collector][output-collector]

These are inspected implementation capabilities. The generic DeepSpec extractor
does not by itself establish correct GLM stream reduction or capture parity.
The capture job still needs a validated GLM adapter and a throughput measurement.

## What hosted generation must preserve

Prefer an API that returns the full reasoning text and final answer, rather than
only a web page's displayed answer or a reasoning summary. Z.ai documents separate
`reasoning_content` and `content`; other providers use different field names.
A token count for hidden reasoning cannot substitute for the actual sequence.
[Thinking API examples][thinking-api]

Store the complete raw request and response, or ordered streaming events, with:

- The full messages and regenerated history, including any retained reasoning.
- Requested model, explicit max effort, history policy, sampling and length settings.
- Complete reasoning and answer text; original token IDs when available.
- Finish reason, errors, usage, response identifiers, and provider/model provenance.

Preserve cutoff information. A length-limited response is not proof that the
model finished naturally; do not add a synthetic reasoning closer or end token
to conceal truncation. [Chat-completion schema][zai-chat]

The endpoint's documented controls must actually map to max effort. In our pinned
GLM template, max is an instruction applied to the same model, not evidence of
different "Max" weights. History clearing is an independent setting. A model
label alone does not establish checkpoint revision, precision, server template,
or actual generation policy. [Pinned card][glm-card] · [Pinned template][glm-template]

## Text reuse versus exact generation replay

Ordinary chat-completion APIs do not guarantee the rendered prompt's token IDs,
all emitted token IDs, terminal-token identity, or a model-weight revision.
Decoding then retokenizing text need not reproduce the original token sequence.
`finish_reason=stop` does not identify which stop token or sequence ended it.
Standard logprob entries expose token strings and bytes rather than token IDs.
[Chat-completion fields][openai-chat] · [Logprob fields][openai-logprobs]

The pinned Speculators regeneration implementation requests `return_token_ids`
and consumes `prompt_token_ids` and `choices[].token_ids`. A generic hosted
endpoint is therefore not automatically compatible with that exact generator.
[Regeneration requirements][regeneration-cli] · [Implementation][regeneration-code]

Missing remote token IDs or revision details do not make the text unusable. We
can tokenize it with our pinned template and compute internally consistent
features and teacher labels from our pinned target. Those are the states of
our replay, not recovered copies of the provider's states.

The distinction is whether we can claim a faithful, matched max-generation
trajectory. Unknown remote conditioning or incomplete reasoning leaves a
distribution mismatch to declare, rather than automatically corrupting the
replayed tensors. A final-answer-only export may be usable as external text,
but it does not satisfy the intended full max-reasoning corpus.

The user has not approved replacing the matched-target assumption with an
unknown-provider data policy. Provider qualification belongs to the remaining
dataset decision.

## What a normal endpoint cannot supply

Text, sampled-token logprobs, and even full output probabilities do not supply
the intermediate mHC features used as drafter inputs. Our architecture needs
those features in addition to teacher supervision. [Target contract][target-contract]

Speculators' feature-extraction client uses a specially configured server and
expects a hidden-state artifact handle. This is custom backend functionality,
not a standard chat-completion guarantee. A provider offering such an export
could perform capture on our behalf. [Feature client][feature-client]

An ordinary endpoint can support answer inspection, completion-length statistics,
and service-level latency measurements. It cannot evaluate our custom drafter's
actual acceptance or speedup without integration on the target side. The first
real evaluation needs a target-plus-drafter backend, correct recurrent-state
recovery, and a target-only baseline on the same hardware and workload.
[Evaluation requirements][target-contract]

## Next check

The [provider review](hosted-provider-qualification.md) records published access,
effort controls, reasoning fields, limits, and the proposed temperature-zero
comparison. Next qualify the chosen API with a small response before planning
bulk collection or paying for the self-hosted reference run.

The cost-saving path to investigate is hosted generation first, a bounded
feature-capture job later, offline drafter training, and a bounded evaluation
job. Published allowances have been checked, but actual account capacity and
response fidelity remain untested. This review ran no hosted inference or GPU jobs.

## Sources

[decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4
[max-choice]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6388565084
[deepspec-data]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/README.md#L5-L105
[cache-forward]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/prepare_target_cache.py#L83-L134
[capture-batches]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/prepare_target_cache.py#L254-L312
[cache-payload]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/prepare_target_cache.py#L306-L327
[glm-forward]: https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/models/glm5_next/modeling_glm5_next.py#L1494-L1511
[glm-text-forward]: https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/models/glm5_next/modeling_glm5_next.py#L1426-L1511
[glm-output-head]: https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/models/glm5_next/modeling_glm5_next.py#L2240-L2258
[output-collector]: https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/utils/output_capturing.py#L234-L305
[glm-config]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json
[approved-contract]: first-drafter-recommendation.md#approved-model-contract
[feature-contract]: first-drafter-recommendation.md#broad-capture-and-sixseven-feature-comparisons
[trainer-startup]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/trainer/base_trainer.py#L251-L282
[thinking-api]: https://docs.z.ai/guides/capabilities/thinking
[zai-chat]: https://docs.z.ai/api-reference/llm/chat-completion
[glm-card]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/README.md
[glm-template]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/chat_template.jinja
[openai-chat]: https://github.com/openai/openai-python/blob/718aee979a9c334d37302aeff21cee6cbff4d43c/src/openai/types/chat/chat_completion.py
[openai-logprobs]: https://github.com/openai/openai-python/blob/718aee979a9c334d37302aeff21cee6cbff4d43c/src/openai/types/chat/chat_completion_token_logprob.py
[regeneration-cli]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/docs/cli/response_regeneration.md#L141-L167
[regeneration-code]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/scripts/response_regeneration/script.py
[target-contract]: ../target-contract.md
[feature-client]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/data_generation/vllm_client.py#L94-L122
