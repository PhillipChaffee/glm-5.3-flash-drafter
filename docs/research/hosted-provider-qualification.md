# Hosted GLM candidates and temperature-zero qualification

Documentation checked on 2026-10-24 for the [dataset decision][decision].
The user [selected temperature zero][temperature-choice] and proposed comparing
the named providers with a briefly self-hosted pinned target. Max effort remains
approved for generation and initial evaluation. No inference request, subscription,
credential creation, or GPU provisioning ran during this review.

## Current generation choice

On 2026-10-26, the user selected running the pinned target ourselves on Modal
rather than risk unknown third-party generation behavior. This replaces the
Munito-first, OrcaRouter-second qualification path below. The earlier hosted/local
uncertainty fallback was not selected.

Pin the target revision, tokenizer, and chat template. Validate the selected
runtime and numerical settings before generation. This is a planning choice,
not a qualified GPU environment or authorization to deploy or spend. The hosting
choice covers generation. Capture, training, and evaluation arrangements remain open.

## Earlier qualification order

The user accepted Munito first, with OrcaRouter second, for qualification.
Neither has passed testing or been selected for bulk collection.
Munito's documentation
explicitly specifies GLM's max effort and separate reasoning output. OrcaRouter
has a capped free route, but its GLM-specific effort mapping needs confirmation.
OpenCode Go is paid; its separate free offer has client restrictions, and the
published output-use restrictions need clarification before dataset collection.

This ranks documentation and access suitability, not measured output fidelity.
None of the three establishes identity with our frozen target revision
`46a050bec13002ad29ee795c16e61cf4fa3c4a9c`.

| Candidate | Access and published allowance | Max effort and reasoning | Main remaining gap |
| --- | --- | --- | --- |
| Munito | Conditional free API tier; 20 requests/minute, 100k input and 15k output tokens/minute for GLM | Explicit `reasoning_effort=max`; Chat returns `message.reasoning` and `message.content` | Account eligibility, actual response behavior, target revision/precision/template |
| OrcaRouter free route | $0/request; unpaid tier 10 requests/minute and 50/day; GitHub-linked account requirement | Generic effort controls; reasoning returned where upstream provides it | GLM-specific max mapping and complete reasoning availability |
| OpenCode Go | $10/month; Go Plus $40/month; raw API available for subscribers | Client catalog lists low/high/max and `reasoning_content`, with a Go-verification caveat | Collection-use restrictions, effective controls, and backend identity |

Sources: [Munito reasoning][munito-reasoning], [Munito limits][munito-limits],
[OrcaRouter model][orca-model], [OrcaRouter free limits][orca-limits],
[OrcaRouter reasoning][orca-reasoning], and [OpenCode Go][go-docs].
These are changeable published limits, not measured capacity or account guarantees.

## Reasoning-history guidance checked on 2026-10-25

The user wants the training history to match deployed use. The documentation
does not establish a universal `clear_thinking` setting across providers.
The pinned model card recommends true for chat, but current guidance distinguishes
general chat from coding and agent workflows.

The [current Z.ai Flash guide](https://docs.z.ai/guides/vlm/glm-5.3-flash#how-to-use)
recommends `thinking.clear_thinking=false`. The
[thinking-mode guide](https://docs.z.ai/guides/capabilities/thinking-mode#preserved-thinking)
says preserved thinking is enabled by default on the Coding Plan and disabled
by default on the standard API. The
[API schema](https://docs.z.ai/api-reference/llm/chat-completion.md)
defaults to true and recommends it for general chat or lightweight tasks.
It describes false as retaining complete, unmodified historical reasoning.

The [Together guide](https://docs.together.ai/docs/glm-5.3-quickstart#preserve-thinking-across-turns)
covers GLM-5.3 and Flash, with examples using the full model. It recommends
`chat_template_kwargs={"clear_thinking": false}` for coding and agent workflows.
That is documented guidance, not a measurement of all Together requests.

Munito's [reasoning guide][munito-reasoning] lists GLM effort controls but does
not establish the history-clearing default or advertise a `clear_thinking` option.
It says unsupported template options return HTTP 400. Its returned `reasoning`
field alone does not establish how earlier reasoning is accepted or rendered.
No inference request tested that behavior.

The user selected retained earlier reasoning for the intended coding and multi-turn
workload, following the current Flash guidance. Use `clear_thinking=false` and
preserve the earlier reasoning in later inputs. Provider support and input
agreement remain unverified. Each current response keeps its reasoning in its
own training record.

## Munito

The model is `zai-org/glm-5.3-flash`, using OpenAI-compatible base URL
`https://api.munito.ai/inference/v1`. Its reasoning guide explicitly supports
low/high/max; `none` selects low because this GLM always reasons. Chat Completions
uses `reasoning_effort`; Responses uses `reasoning.effort`.
[Model documentation][munito-model] · [Reasoning guide][munito-reasoning]

Chat returns reasoning in `message.reasoning`, not the `reasoning_content` field
used by some other providers. Streaming uses `delta.reasoning` and `delta.content`.
The Messages interface describes its thinking block as the model's text, not
a summary. This is a documented representation; token-exact completeness has not
been tested. [API compatibility][munito-compatibility]

The Chat reference accepts temperature in the range 0–2. `max_tokens` covers
reasoning and answer together; a cutoff can leave `content` null with
`finish_reason=length`. Documented support for zero is not an empirical guarantee
of repeatability. [Chat reference][munito-chat]

Free access requires phone verification and abuse checks, depends on capacity,
and may have account-specific limits. No daily/monthly allowance or promotion
end date was found in the reviewed pages. The read-only connected model catalog
listed this model as available, with 1,048,576-token context and 943,718 maximum
output tokens. Those metadata values do not establish this account's free-tier
eligibility or usable per-request output allowance. [Limits][munito-limits] ·
[Terms][munito-terms]

An EU endpoint can fix the region, not the model-weight revision. Overflow is
off by default; free requests cannot overflow. Keep overflow off for comparison
and collection. No public target SHA, precision, tokenizer revision, server
template, exact token-ID export, or backend-version pin was found.
[Overflow policy][munito-overflow]

The reviewed terms permit API integration, claim no ownership of generated
outputs, and prohibit bypassing limits. No explicit synthetic-data or drafter-training
prohibition was found there. This finding is bounded to the reviewed
terms; model-specific terms can also apply. [Terms][munito-terms]

### Collection time at the published base rates

The free base limits apply per organization and model. Other traffic for that
model shares the allowance. At the sustained base rates, a planning floor in
minutes is:

```text
max(request_count / 20,
    total_input_tokens / 100000,
    total_output_tokens / 15000)
```

This assumes one completion per request, exclusive quota, enough concurrency,
and continuous capacity without retries. It is not an exact wall-clock bound.
The documented rates do not specify every window, burst, or reservation rule.
Spare capacity can permit higher rates, while latency and capacity waits can
lengthen collection. [Rate limits][munito-limits]

With a mean input of 1,000 tokens per request, output quota dominates these
illustrative cases:

| Requests | Mean output 2,000 tokens | Mean output 8,000 tokens |
| --- | --- | --- |
| 1,000 | About 2.22 hours | About 8.89 hours |
| 10,000 | About 22.22 hours | About 88.89 hours, or 3.70 days |

The mean output includes reasoning and the final answer. Streaming
`usage.completion_tokens` already includes reasoning tokens. Do not add the
reasoning breakdown to that total again. Max effort does not specify a mean
response length. [Reasoning][munito-reasoning] · [Streaming usage][munito-streaming]

Consuming the entire proposed 250,000-output-token ceiling requires 16 minutes
40 seconds of output quota at the base rate. That ceiling remains an unapproved
measurement proposal, not the full training total. The
[runnable guide example](../learning/guides/pilot-controls-and-metrics/collection_examples.py)
computes these figures from exact fractions.

The reviewed pages publish no numerical daily/lifetime free allowance or fixed
expiry. Capacity and eligibility conditions still apply. The documented free
rates therefore do not establish permanent or unlimited free access.
[Pricing and free access][munito-pricing] · [Terms][munito-terms]

### Multiple responses and repeated prefixes

Temperature one does not request multiple responses. The checked Chat reference
and compatibility pages do not establish support or accounting for `n > 1`.
An OpenAI-compatible interface or a `choices` array does not establish that support.
[Chat reference][munito-chat] · [Compatibility][munito-compatibility]

Munito documents automatic reuse of repeated token prefixes, but cache hits are
not guaranteed. Its documentation includes cached tokens in input-usage totals
without establishing whether they consume the input-token rate allowance.
Count all input tokens conservatively until that accounting is confirmed.
Every generated response still consumes output usage and quota.
[Prompt caching][munito-caching] · [Rate limits][munito-limits]

With unchanged mean lengths, ten separately requested responses multiply request,
input, and output counts by ten. Training epochs reuse stored examples and
compatible features. They do not trigger those generation requests again.
The [counting example](../learning/guides/pilot-controls-and-metrics.html#responses-epochs)
separates collection, example visits, and training exposure.

## OrcaRouter

The free model ID is `z-ai/glm-5.3-flash-free`, using
`https://api.orcarouter.ai/v1/chat/completions`. The model page and public metadata
advertise $0/request, 1,000,000-token context, and 128,000 maximum output tokens.
The free guide additionally describes a lower-tier prompt cap without giving
its value. [Model page][orca-model] · [Public model metadata][orca-metadata]

Live public tier metadata showed 10 requests/minute and 50/day below $20 lifetime
paid, versus 20/minute and 800/day at $20 or more. Unpaid API access requires an
established GitHub account linked to the workspace owner. Free capacity and model
availability may change. [Public limits][orca-public-limits] · [Free guide][orca-limits]

The route lists temperature and reasoning controls. Its generic guide documents
low/medium/high, with max on some models; it does not establish GLM's effective
max mapping. The gateway exposes `reasoning_content` only where the upstream
provides it. Prefer the documented Chat interface for qualification rather than
assuming its Anthropic-to-effort translation preserves GLM max unchanged.
[Reasoning guide][orca-reasoning]

The route does not publish our target revision, precision, tokenizer/template,
or a token-ID interface. Routing headers do not identify the serving upstream.
Workspace/key prompt defaults can also prepend messages; those must be absent
or explicitly accounted for in a comparison. [Response headers][orca-headers] ·
[Prompt defaults][orca-prompts]

The reviewed terms contain no explicit synthetic-data or training prohibition;
they retain upstream policy obligations and prohibit bypassing limits. Generic
fallback documentation is inconsistent with the free guide's no-paid-fallback
statement, so use a direct free route without a fallback chain when qualifying.
[Terms][orca-terms] · [Free guide][orca-limits]

## OpenCode Go and the separate free route

Go is a subscription, not the free offer: $10/month, or $40/month for Go Plus.
The raw Chat endpoint is
`https://opencode.ai/inference/go/openai/v1/chat/completions`, with model
`glm-5.3-flash` and a subscribed workspace's API key. Its client metadata lists
low/high/max but explicitly notes that those levels were not verified on Go.
[Go documentation][go-docs] · [Client metadata][go-model-metadata]

Console also lists a separate `glm-5.3-flash-free` promotion. Its free chat models
are restricted to the OpenCode client; the API documentation says outside clients
receive HTTP 403. Calling through a coding-agent harness would also introduce
agent instructions, tools, and possibly history compaction, unlike a plain
controlled prompt request. [Free models][zen-free] · [API authentication][go-api]

The published terms prohibit automatically/programmatically extracting data or
output and using output to develop models that compete with the service or
third-party models. They also restrict storing significant portions of content. The
competing-model clause has that qualifier; it is not a blanket statement that
every drafter competes. The broad extraction restriction nevertheless needs
provider clarification for our proposed automated collection, particularly given
the separately documented API access. [Terms, restrictions 5, 7, and 12][go-terms]

The reported API fields and model name also do not establish a pinned revision,
full reasoning fidelity, effective zero-temperature sampling, or server template.
Go is therefore not the preferred collection candidate on present evidence.

## Proposed bounded comparison

The user's same-prompt idea is a useful behavioral smoke test. Spend the free
API checks first, then rent target-capable compute only after a candidate returns
the required fields. The exact hardware, runtime, output budget, and fixture set
remain to be agreed before execution.

1. **Check the candidate API.** Use direct raw requests, max effort, temperature
   zero, and explicit common sampling, stop, and output-limit settings. Save the
   request, raw response/stream, headers, reasoning, answer, usage, and finish
   reason. Confirm the account is using the intended free route/tier.
2. **Check repeatability before cross-provider parity.** A proposed small set is
   one short chat/instruction prompt, one math prompt, and one coding prompt,
   each repeated twice per candidate. Begin with single-turn inputs; add a
   history-sensitive fixture once the history policy is settled.
3. **Run the pinned reference once it is ready.** Use the same visible messages,
   controls, and output budget; record the actual rendered prompt token IDs,
   target/tokenizer revisions, precision, serving build, and generated token IDs.
   Repeat the reference fixtures too. This is target-only generation, before
   a trained drafter exists.
4. **Compare complete trajectories.** Compare reasoning and final answer
   separately, including exact equality and the first divergence. Remove only
   documented transport/field framing; do not normalize away differences in the
   actual text. Compare original token IDs if both sides provide them; otherwise
   label comparisons as text or retokenized text, not original-token parity.
5. **Treat incomplete outputs separately.** A response that hits a length limit
   does not count as a complete match or mismatch. Record the cutoff and adjust
   the fixture/budget before using it for qualification.

At temperature zero, greedy selection depends on scores for the full input.
Backend precision, batching, kernels, prompt rendering, or a near-tie can cause
divergence even for the same nominal weights. Conversely, matching a few outputs
does not prove identical weights, hidden states, or future outputs.
[Greedy and template review](thinking-mode-drafter-acceptance.md#temperature-zero-generation-control-versus-output-packaging)
· [Backend reproducibility guidance][vllm-reproducibility]

Repeated exact matches would provide evidence of agreement on the tested cases.
Mismatches would prompt checking the mode, prompt/history, truncation, routing,
and numerical settings; they do not automatically prove the hosted text is
unusable. Final-answer equality alone is weak evidence for the reasoning-token
trajectory. Any corpus collected despite unverified remote conditioning must
retain that provenance rather than claim universal pinned-target equivalence.

This qualification does not measure drafter acceptance. All selected text still
needs pinned-target replay and feature extraction for the approved architecture.
No provider has passed the proposed test yet, and no bulk generation is approved.

## Sources

[decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4
[temperature-choice]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6388809699
[munito-model]: https://docs.munito.ai/models/zai-org-glm-5-3-flash
[munito-reasoning]: https://docs.munito.ai/reasoning
[munito-limits]: https://docs.munito.ai/rate-limits
[munito-compatibility]: https://docs.munito.ai/api-compatibility
[munito-chat]: https://docs.munito.ai/api/createChatCompletion
[munito-streaming]: https://docs.munito.ai/streaming
[munito-caching]: https://docs.munito.ai/prompt-caching
[munito-pricing]: https://docs.munito.ai/models#pay-for-usage
[munito-terms]: https://legal.munito.ai/terms
[munito-overflow]: https://docs.munito.ai/overflow
[orca-model]: https://www.orcarouter.ai/models/z-ai/glm-5.3-flash-free
[orca-metadata]: https://www.orcarouter.ai/api/public/models/z-ai/glm-5.3-flash-free
[orca-public-limits]: https://api.orcarouter.ai/api/free-package/public
[orca-limits]: https://docs.orcarouter.ai/routing/free-models
[orca-reasoning]: https://docs.orcarouter.ai/advanced/reasoning
[orca-headers]: https://docs.orcarouter.ai/routing/response-headers
[orca-prompts]: https://docs.orcarouter.ai/features/prompts
[orca-terms]: https://www.orcarouter.ai/terms.html
[go-docs]: https://opencode.ai/docs/go/
[go-model-metadata]: https://raw.githubusercontent.com/anomalyco/models.dev/dev/providers/opencode-go/models/glm-5.3-flash.toml
[zen-free]: https://opencode.ai/docs/zen/#free-models
[go-api]: https://opencode.ai/v2/docs/console/api/inference#authentication
[go-terms]: https://opencode.ai/legal/terms-of-service
[vllm-reproducibility]: https://github.com/vllm-project/vllm/blob/e7473bf6862289f0647d1f4b01498288b181e063/docs/usage/reproducibility.md#L3-L20
