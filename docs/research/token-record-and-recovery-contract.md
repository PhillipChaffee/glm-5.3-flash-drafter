# Token records and recovery: approved controls 27–28

Evidence collected: 2026-10-26. The user [approved controls 27–28][approval]
on 2026-10-27 and required generation-method selection to follow these capabilities.

## Approved contracts

For control 27, require exact engine token records and traceable stopping evidence.
Parsed text alone is insufficient. For control 28, use one persistent collection
journal to record attempts, retained responses, and resource accounting.
Separate feature compatibility from generation settings and training choices.

Self-hosting the pinned GLM-5.3-Flash model on Modal is approved. These contracts
do not select a runtime, storage backend, GPU configuration, or spending budget.
CPU checks support the token and recovery findings below. They do not qualify
GLM inference or Modal durability.

## Control 27: preserve the engine's input and output

### Tokens and stopping

Save the unpadded prompt IDs and the completion IDs retained by the engine after
stop processing. Save each later turn's submitted prompt too. Reconstructing it
from displayed messages can change whitespace or omit a generated terminal token.

The pinned GLM assets configure these end-of-response IDs: [T]

| ID | Meaning |
| --- | --- |
| `154820` | End-of-text marker; also the padding ID |
| `154827` | User marker |
| `154829` | Observation marker |

Remove padding by position or recorded length. Deleting every occurrence of
`154820` also deletes a generated terminal token. The user marker is a legitimate
stop ID. Its presence alone does not establish a supervision error.

Record completion status, finish reason, stop reason, effective stop configuration,
final token ID, and usage availability. A missing `stop_reason` is not automatically
a failure. Inspected vLLM code can finish on its primary EOS without populating
that field. Conversely, a final stop ID alone is insufficient. Historical SGLang
code can substitute a stop ID after an invalid-ID error. [V-stop] [SG]

Initially train only on completed responses with verified boundaries and explainable
termination. Preserve truncated, interrupted, and uncertain captures for diagnosis.
Avoid extra string stops initially because they can truncate displayed text inside
a token. [V-stop]

### Reasoning and streamed output

The template supplies the opening `<think>` marker in the prompt. With
`clear_thinking=false`, it retains earlier `reasoning_content`. It strips answer-edge
whitespace and appends no terminal token when rendering an assistant message.
Both thinking-marker IDs have `special:false`. The CPU fixture also placed literal
`<think>` text in a user message. Marker presence alone cannot establish which
response owns a position. [T] [CHECK]

Keep token records authoritative. Parsed reasoning and answer text are derived
views. An adapter must map vLLM's `reasoning` response field into the template's
`reasoning_content` field deliberately. For Chat capture, request
`return_token_ids=true` and `include_reasoning=true`. Disabling reasoning can
suppress token metadata when a parser is active. [V-chat]

Streaming requires an explicit assembly mode:

- Native cumulative output contains the completion so far. Copy each update,
  require the preceding snapshot to be its prefix, then replace the preceding list.
- Chat delta output contains newly returned tokens. Append each chunk once for
  its request and choice, including chunks with empty text.
- Never concatenate cumulative snapshots or deduplicate token values. Repeated
  tokens are valid.

At the inspected vLLM pin, native output defaults to cumulative. Chat streaming
explicitly selects deltas. A terminal delta remains a delta, not a complete response
snapshot. Native capture with `output_kind=RequestOutputKind.CUMULATIVE` and `n=1` permits
comparison against the same request's complete terminal list. This is a candidate
capture design, not a runtime selection. [V-stream]

If the journal stores only each new suffix, record its starting token offset.
Require contiguous offsets and exact equality with the terminal full list.
Length agreement alone is insufficient. Another generation request cannot supply
an independent record of the first request's output.

### Supervision and the first token

Separate current-response ownership from positions that produce draft loss.
Earlier messages remain visible context and receive no current-response loss.
In the inspected DeepSpec evaluation path, the target emits the first completion
token. That token becomes the draft anchor, the known token whose successors the
drafter predicts. Its exclusion as a draft prediction is intentional in this path.
The research did not demonstrate an off-by-one bug. [D]

For ownership mask `[0,0,1,1,1,0]`, the extracted helpers select anchors 2 and 3.
They supervise successor positions `[3,4]` and `[4]`, using teacher rows `[2,3]`
and `[3]`. A one-token completion supplies no successor example. An observed EOS
position can be eligible. Padding and positions beyond termination cannot. [CHECK]

Observed tokens define history and position ownership. The approved cross-entropy
labels remain the replay teacher's most likely next tokens. Preserve untempered
teacher probabilities, total-variation loss, and confidence targets. A sampled
terminal ID does not automatically become the cross-entropy label. [LOSS]

## Minimum records and separate identities

The [glossary](../../CONTEXT.md) defines the terms used here. Logical turn identity
identifies the source turn independently of attempts. A training view selects
saved data for a training run.

| Record | Minimum contents |
| --- | --- |
| Logical turn | Pinned source/file identity, source-record digest, conversation and turn ordinal, regenerated-version identity, prompt family, split |
| Generation attempt | Unique ID, logical turn, retained parent turn, prompt IDs/digest, generation recipe, retry ordinal, reservation, timestamps, operation ID, outcome, usage or explicit uncertainty, artifact checksums |
| Generation recipe | Model/config/tokenizer/template pins; requested and resolved sampling, stopping, reasoning-history and numerical settings; limits and runtime provenance |
| Collection journal | Admitted attempts, outcomes, retained-turn selections, accounting, outstanding reservations, original deadline, artifact references |
| Capture configuration | Target execution and extraction settings, including token inputs, positions, feature semantics, precision, backend and hardware provenance |
| Training view | Selected records and positions, supervision masks, feature order/window, filtering, weights and teacher readout |

Save raw requests and output events alongside these records, excluding credentials.
Keep retry numbers and sampling settings outside logical turn identity. Freeze the
generation recipe within a collection: temperature 1, top-p 0.95, maximum reasoning
effort, and retained reasoning history. Changed settings require an explicit new
collection rather than an unnoticed change to resumed work.

## Control 28: one journal, one owner

### Candidate journal implementation

Use immutable attempt artifacts and one authoritative collection journal.
Implement the journal as immutable, numbered snapshots with predecessor checksums.
Each snapshot records attempts, selections, accounting, and artifact references.
The artifact manifest belongs inside that journal, not in a separate accounting system.

Assume one identified owner. If the previous owner is uncertain, reconcile it
before starting another owner. A one-container setting does not exclude another
App or session. Modal Volumes do not support distributed file locking. [M-storage]

This journal layout remains an implementation candidate. The recovery requirements
are approved, but the recorder is not implemented. Local rename, `fsync`, or a
successful file write does not establish cloud crash-atomic publication across files.

### Admission, completion, and recovery

Apply this ordering:

1. Record the generation attempt and reserve its full output allowance durably
   before submission.
2. Persist partial output periodically. Only acknowledged durable output is
   promised recoverable.
3. Make sure that completed tokens and termination agree, then durably store
   the immutable artifact and checksum.
4. Publish one durable journal transition selecting the retained response and
   settling its accounting.
5. Start the next turn only after that acceptance is durable.

This preserves earlier valid responses when a later turn fails. Recovery resumes
from the retained prefix. A durable artifact without acceptance can be inspected
and adopted without another generation request.

Late conflicting results cannot replace an accepted turn or its descendants.
Preserve complete journal history when a trailing write is incomplete. Stop on
interior corruption or an unreconciled newer state. Never silently revert to an
older budget snapshot.

### Budgets and uncertain attempts

Preserve the approved pilot limits across restart:

- At most 65,536 input tokens and 32,768 output tokens per attempt.
- At most 50 attempts and 500,000 accounted output tokens.
- The original two-hour absolute deadline.
- At most two transient retries per turn.

Count admission before submission. Each collector retry is another generation
attempt. Settle accounting once. Unknown usage retains its full reservation.
Do not add reasoning-token counts twice when completion usage already includes them.

Before admission, require this accounting condition:

```text
settled output + unresolved reservations + new reservation <= 500000
```

If submission succeeds but its reply is lost, the attempt remains uncertain and
counted. Save operation IDs when available and reconnect before admitting replacement
work. The inspected Modal public spawn API provides no caller-owned cross-restart
idempotency key. Application retry settings also do not cover every infrastructure
re-execution. Platform re-entry must pass durable admission checks before decoding
again. Stop if ownership or prior execution cannot be reconciled. [M-retry]

The journal can select at most one retained response per logical turn. It cannot
guarantee exactly-once physical inference. These limits are therefore not a proven
hard cap on GPU work during ambiguous infrastructure failures.

Freeze the deadline no later than first dispatch authorization. Reject new work
at expiry and request cancellation. A Modal Function timeout applies per execution
attempt, excludes scheduling, and can overrun. A result-wait timeout does not cancel
generation. Physical cancellation at the deadline needs a live test. [M-lifecycle]

### Storage remains open

A single identified Volume v1 is a provisional pilot candidate. Successful explicit
`commit()` acknowledges durable storage. Other mounted containers need `reload()`
to see changes. Failed or lost acknowledgement does not prove that nothing committed.
Background and shutdown commits are not per-attempt durability barriers. [M-storage]

The documentation checked on 2026-10-26 warns that Volume v2 cannot guarantee
against data loss. Do not assume that it is suitable for authoritative records
without further review. Neither backend was tested here.

If overlapping writers become necessary, reconsider the design. Native object-store
conditional writes or a transactional service are alternatives. Shared-volume SQLite
is not a distributed-lock substitute. Bucket mounts do not provide ordinary rename
and append semantics. [M-alternatives]

## Feature reuse depends on what changed

A feature cache contains saved training data. It is distinct from runtime inference
state and prompt caching. Preserve the selected raw stream means
`M20,M28,M32,M36,M40,M44`, with separate raw `M45`. Apply the target's final RMSNorm
exactly once to raw `M45`. Raw and normalized final states are not interchangeable.
Record compute, reduction, and storage precision separately. [F]

The capture configuration must identify attention masks, positions, initial-state
policy, completed-block boundaries, stream reduction, and normalization placement.
Keep backend, kernel, image, GPU topology, quantization, batching, and chunking
provenance with each capture. Matching tensor dimensions alone does not establish
compatibility. [CACHE]

| Change | Recommended treatment |
| --- | --- |
| Optimizer, learning rate, loss/example weights | Reuse sufficient raw features; update training settings or training view |
| Supervision masks, eligibility, feature ordering or direct window | Rebuild the training view if required positions/features exist |
| Missing feature taps or token positions | Replay the target to capture them |
| Sampling settings, with identical saved tokens and capture computation | Raw features can remain usable; old responses do not become samples from the new policy |
| Earlier tokens/reasoning, attention masks, positions or initial state | Recapture affected target computation |
| Weights, precision, quantization or feature definitions | Record a new capture configuration; recapture as needed |
| Backend, kernels, GPU topology, batching or chunking | Keep producer provenance separate; qualify numerical compatibility before combining |

Raw means cannot recover individual streams. Pooled statistics cannot recover
tokenwise features. Cosmetic code changes do not automatically invalidate all
features. Compare relevant fields while retaining exact source provenance.
A training checkpoint has a separate exact-resume contract. [CACHE]

## What other drafter projects use

| Evidence | Observed practice | Limit |
| --- | --- | --- |
| Speculators regeneration code | Returned token IDs; prompt-zero/completion-one masks; decoded text for review | Drops separate earlier reasoning and rejects reasoning-only responses with empty content |
| DeepSpec code | Whole-conversation assistant masks; token/feature storage; structural checks; target-issued first anchor | Parser registers Qwen/Gemma, not GLM; extractor is not a qualified raw-`M45` GLM extractor |
| Earlier local GLM work | Input-index resume repair and completed cache-slice merge | Does not establish the proposed per-turn journal or feature equivalence |

These are inspected implementation choices. They do not establish which published
training runs used every setting or recovery guarantee. vLLM stream modes are tool
defaults. Recovery and compatibility requirements follow the [user's approval][approval].
The journal layout remains an implementation candidate. [SPEC] [D] [CACHE]

Historical tool output reported 37 overlapping source rows after line-count resume.
The repair tracked input indices and removed torn tails. Recovered post-fix kill
attempts happened after generation finished. A reported merge of seven slices,
686 samples, seven shards, and 34.7 GB established structural completion.
No recovered binary comparison established identity or feature semantics. [H]

An earlier allegation that a generated user marker was necessarily invalid was
corrected because `154827` is a configured EOS ID. That correction did not recover
original historical terminal tokens or prove cache/logit parity. [H]

## Executed CPU checks

The final checker and the parent's independent rerun exited successfully. They used
pinned tokenizer/template assets and extracted, hash-checked upstream functions.
They demonstrated these results: [CHECK]

- The template supplies reasoning markers and strips answer-edge whitespace.
  Positional unpadding preserves a synthetic EOS token.
- DeepSpec anchor and teacher-row indexing matches the expected successor positions.
- Line-count resume duplicates and skips input rows. Input-index repair handles
  noncontiguous completion and torn tails, but still marks errors done and skips
  malformed interior rows.
- A later request failure removes an earlier regenerated answer from the saved
  error row. The writer counts usage in memory, then removes it before saving.
- Copied cumulative replacement preserves repeated tokens in a synthetic stream.
  Concatenation duplicates tokens, while value deduplication loses valid repeats.

The stream fixture did not call an engine. Extracted functions did not exercise
complete packages. No model weights, GLM logits, cache merge, Modal durability,
GPU cancellation, or performance tests ran.

### Portable rerun

From the repository root, provide an isolated Python environment and repositories
containing the pinned Git objects. Supply an existing, session-owned scratch
directory for temporary fixtures. The runner does not install dependencies.

```bash
bash docs/research/token-record-and-recovery/check-contract.sh \
  /absolute/path/to/check-env/bin/python \
  /absolute/path/to/DeepSpec \
  /absolute/path/to/GLM-5 \
  /absolute/path/to/owned-scratch
```

Verified versions are Python 3.12.13, Torch 2.9.0, tokenizers 0.22.1, and Jinja2
3.1.6. These are CPU research versions, not a training environment. The checker
rejects optimized Python execution with `Assertions must be enabled`. Its negative
test exited 1 before probes ran.

Final script SHA-256:

```text
2e0aa6cfd73c52c914e6b88b579019583bdbe5561f48318f31db2904faf04c6d
```

## Approved decisions and generation-method selection

Exact token capture adds storage and recording work. It also excludes otherwise
usable text when token capture fails. Saving only parsed text is simpler, but it
cannot recover every original boundary or submitted prefix.

Durable admission adds storage waits. Conservative accounting can consume allowance
after a crash even when decoding never began. This reduces collection yield when
execution is uncertain, while preserving the selected accounting rules.

Control 27: require exact prompt/completion IDs, explicit stream semantics,
traceable termination, current-turn ownership, and preserved teacher-argmax supervision.

Control 28: require a single-owner collection journal, durable admission/accounting,
per-turn acceptance, conservative treatment of uncertain attempts, and field-based
feature compatibility.

The user approved both contracts and required a generation method that can satisfy
them. Assess the runtime, API/recorder, storage, and orchestration as one method.
For each requirement, identify the supplying component, supporting evidence, and
remaining qualification work. Reject a method with an unmet requirement rather
than reduce the required records or substitute retokenized text.

The [stack decision](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/5)
owns method selection. The reuse decision owns required adaptations, and the
first-run protocol must require end-to-end qualification before collection.
Runtime and storage selection remain open. Test live streams and all stop IDs,
retained reasoning, exact prompt capture, and durable per-turn recovery.
Test lost acknowledgements, stale mounts, competing owners, unknown usage, and
interruption near every budget and deadline boundary. GLM features and teacher
logits need their separate qualification before training.

## Sources and provenance

### Pinned model and implementation sources

[T] Target assets: `zai-org/GLM-5.3-Flash`, revision
`46a050bec13002ad29ee795c16e61cf4fa3c4a9c`.

- [Generation configuration](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/generation_config.json), lines 3–10. Local [generation_config.json](../../reference/glm-5.3-flash/generation_config.json).
- [Tokenizer](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/tokenizer.json), lines 6–94 and 195–211. Local [tokenizer.json](../../reference/glm-5.3-flash/tokenizer.json).
- [Template](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/chat_template.jinja), lines 1–4, 140–164, and 255–257. Local [chat_template.jinja](../../reference/glm-5.3-flash/chat_template.jinja).
- Local [tokenizer_config.json](../../reference/glm-5.3-flash/tokenizer_config.json), lines 29–30: left padding.

[V-stop] vLLM revision `4e591657157a021cab997f911d67f50c0d18a71e`:

- [Committed-token stopping](https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/v1/core/sched/scheduler.py#L2677-L2697).
- [EOS, stop IDs, and length](https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/v1/core/sched/utils.py#L98-L119).
- [Text suppression and truncation](https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/v1/engine/detokenizer.py#L96-L153).
- [Resolved generation-config EOS settings](https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/sampling_params.py#L775-L803).

[V-chat] vLLM Chat, at the same revision:

- `vllm/entrypoints/openai/chat_completion/serving.py:607–618,737–804,997–1069` ([source](https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/entrypoints/openai/chat_completion/serving.py#L997-L1069)).
- `vllm/entrypoints/openai/chat_completion/protocol.py:70–80,275,432–440` ([source](https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/entrypoints/openai/chat_completion/protocol.py#L432-L440)).
- `vllm/parser/glm47_moe.py:114–127,181–183` ([source](https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/parser/glm47_moe.py#L114-L127)).

[V-stream] vLLM stream semantics, at the same revision:

- `vllm/sampling_params.py:208–214,386` ([source](https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/sampling_params.py#L208-L214)).
- `vllm/v1/engine/output_processor.py:53–79,475–526` ([source](https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/v1/engine/output_processor.py#L475-L526)).
- `vllm/v1/engine/async_llm.py:528–529,789–802` and `vllm/outputs.py:211–252`.
- `vllm/entrypoints/openai/chat_completion/protocol.py:432–440,801–803`.

[SG] Historical SGLang revision
`961bcf481d184be65c2a2879e62faa3e9d2fdc65`:

- [Token IDs through stop and invalid-ID handling](https://github.com/sgl-project/sglang/blob/961bcf481d184be65c2a2879e62faa3e9d2fdc65/python/sglang/srt/managers/schedule_batch.py#L1864-L1875), also lines 1446–1451.
- Under `python/sglang/srt/`: `managers/scheduler_components/output_streamer.py:462–465`, `managers/detokenizer_manager.py:190–219,463–467`, and `managers/tokenizer_manager.py:2559–2599`.
- `entrypoints/openai/serving_chat.py:1235–1239,2391–2443`: Chat rejects `return_token_ids` with streaming at this revision.

[D] DeepSpec revision `005e03b81cec38b7da6399833d609ee89a2587f2`:

- [Anchor eligibility](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/common.py#L109-L120), also lines 172–188.
- [Successor and teacher indexing](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/qwen3/modeling.py#L432-L480).
- [Target-issued first token](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/base_evaluator.py#L345-L383).
- [Draft-anchor handoff](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/dspark/evaluator.py#L109-L124).
- `deepspec/data/parser.py:30–51,96–144,167–180` and `scripts/data/prepare_target_cache.py:96–134`.

Local paths have the prefix `upstream/deepspec/`. The read-only checkout used was
`/Users/phillipchaffee/git/glm-5.3-flash-drafter/upstream/deepspec`.
Its revision matched the pin and its working tree was clean.

[SPEC] Speculators revision `b9c51bcfc134923eae2b6a6f8246ae3500d5c42f`:

- [Regeneration script](https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/scripts/response_regeneration/script.py#L441-L451), also lines 481–527 and 575–599.
- `src/speculators/models/dspark/core.py:155–168` and `src/speculators/models/dflash/core.py:395–443` differ in `sample_from_anchor` behavior. The DeepSpec alignment finding does not apply to every drafter path.

[LOSS] Approved loss: [first-drafter-recommendation.md](first-drafter-recommendation.md#approved-loss-contract), including lines 202–217.

[F] Transformers revision `50e35cc0ca18ec19b80653690de553e6decf74f5`:

- [GLM final normalization](https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/models/glm5_next/modeling_glm5_next.py#L1494-L1511), also lines 65–79 and 332–336.
- `src/transformers/generation/utils.py:3260–3276,3300–3327`: sampled-token append, stopping, and finished-member padding.
- Corresponding local paths are under `reference/transformers/`.

[CACHE] At the DeepSpec pin, `deepspec/data/target_cache_dataset.py:20–35,203–218,239–338,540–606`
and `deepspec/trainer/base_trainer.py:190–230`.
The [cache source](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/data/target_cache_dataset.py#L239-L338)
records structural checks and publication mechanics, not the complete proposed compatibility contract.

### Modal and storage sources

These rolling official documents were inspected on 2026-10-26:

- [M-storage]: [Volumes](https://modal.com/docs/guide/volumes), [Volume API](https://modal.com/docs/sdk/py/latest/Volume), and [lifecycle functions](https://modal.com/docs/guide/lifecycle-functions).
- [M-retry]: [Retries](https://modal.com/docs/guide/retries), [preemption](https://modal.com/docs/guide/preemption), [invocation methods](https://modal.com/docs/guide/function-invocation-methods), [FunctionCall](https://modal.com/docs/sdk/py/latest/FunctionCall), [Apps](https://modal.com/docs/guide/apps), [scaling](https://modal.com/docs/guide/scale), and [concurrent inputs](https://modal.com/docs/guide/concurrent-inputs).
- [M-lifecycle]: [Timeouts](https://modal.com/docs/guide/timeouts), [FunctionCall cancellation](https://modal.com/docs/sdk/py/latest/FunctionCall), and [Servers](https://modal.com/docs/guide/servers). Functions and Servers have different lifecycle semantics.
- Operation identity: [current function-call ID](https://modal.com/docs/sdk/py/latest/current_function_call_id) and [current input ID](https://modal.com/docs/reference/modal.current_input_id).
- [M-alternatives]: [S3 conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html), [Modal bucket mounts](https://modal.com/docs/guide/cloud-bucket-mounts), [SQLite over network filesystems](https://sqlite.org/useovernet.html), [Modal SQLite example](https://modal.com/docs/examples/cron_datasette), and [Modal Dict](https://modal.com/docs/sdk/py/latest/Dict).

Volume v1 has a 500,000-inode limit. The documentation recommends staying below
50,000. Whole-corpus storage layout needs separate review. Modal Dict entries
expire after seven inactive days, so they cannot be the sole permanent journal.

SDK research pin: [`modal==1.6.2`](https://pypi.org/pypi/modal/1.6.2/json), released
2026-10-16. Published archive SHA-256:

```text
f96bcd2de02abb74ac8ec3ff7d62400403633867a42c9c7b43f69f75ea00b952
```

Inspected SDK spans include `modal/_functions.py:502–514`, which separates internal
failures from user retries. `modal/_runtime/task_lifecycle_manager.py:117–142`
logs exit-commit errors. `modal/volume.py:889–905` documents and invokes commit.
Transport RPC retries are separate again: the inspected default is three, while
`Volume.commit` requests up to 90. These are not generation-attempt counts.

### Historical source and Memex provenance

[H] Historical repository: `/Users/phillipchaffee/git/GLM-5`.

| Purpose | Revision |
| --- | --- |
| Before resume repair | `86e1d3a256ae3fb9346ab2dffb1949035681c588` |
| Resume repair, PR 78 | `1356aee0d9d72f3f768b721ee3b78cc7b8bb5306` |
| Usage change | `abe9d0d6503e633b415b0c729b07eefc26ec62a5` |
| Historical audit | `5e87e16dfc1fd7c2f1e4b02b70ef85ba09796a18` |
| Checkout HEAD observed during collection | `5d457e389c85ce92a7ca59ce19d729efff54d283` |

Relevant paths:

- `experiments/glm-drafter/scripts/data/generate_train_data_glm.py:123–176,210–276,336–357` at the repair revision.
- `experiments/glm-drafter/tests/test_cache_resume.py:249–282`.
- `experiments/lib/modal_pipeline.py:250–278` at the audit revision.
- `experiments/glm-drafter/scripts/data/merge_cache_slices.py:113–132,164–230`.
- `experiments/glm-drafter/deepspec_glm/deepspec/modeling/dspark/glm5/modeling.py:481–512`.

The checker reads fixed Git objects rather than dirty historical files. It avoids
the old test `conftest.py`, which rebuilds a shared package directory. The historical
checkout's modified `uv.lock` was preserved. To inspect the repaired source:

```bash
git -C /absolute/path/to/GLM-5 show \
  1356aee0d9d72f3f768b721ee3b78cc7b8bb5306:experiments/glm-drafter/scripts/data/generate_train_data_glm.py
```

Memex retrieval used the local CLI with bounded, non-interactive reads. Repository
`--cwd` filters worked where project filters returned no hits. The collector used
two query-reformulation rounds, then followed identified records. It did not
reindex or treat this active session's proposals as independent evidence.
All records below are machine `local`, source `opencode`.

Resume incident and cache merge, session `ses_ecbd7c9e3ffeHNuK4iB5VlLiVT`, 2026-10-13:

- Failure narrative: `rid1_c9464c777bd500a895a02a8ec1be3d990b197307cd5ab7cccddc8f4475be146c`.
- Tool result reporting 37 overlapping source rows: `rid1_0bb2527b36a85715686a1b70dbfaa423b93c7fbb68f4f7fb77c7ca45509a74da`.
- Closeout admitting post-fix kills occurred after completion: `rid1_34eb647377fe820f005794c6af9f42bd696a79e30faafe3c8ff1a9fe1ce7d8c0`.
- Cache merge tool result: `rid1_cf7e82dbf695d49f289fb6f95978034c81b3e05e7993f2ee5456e4344e3a08e3`.

Cache audit, session `ses_e93deb0d5ffetjFoDIjdq42B33`, 2026-10-24T04:30:25Z:
`rid1_23799d0576c52be2dda489573ead457f7b7d5ce330eea5f02ea1c789c2c6f55d`.

Terminal-mask correction, parent `ses_e941eff34ffeW6LdneqtAhmwNY`, review
`ses_e937316c3ffec04sh4kv4FjgSd`, conclusion 2026-10-24T06:21:33Z:

- Corrected conclusion: `rid1_6c236300d1b9f921c6aa6ddf3b2e391fa6cdbe8298cf285dd2430dfb7b3dd3a7`.
- Failed allegation check: `rid1_5d3947c2858b11489847d55fed9c2535e997510aa5651ee0b1eaa8d5c0c43527`.
- Corrected check: `rid1_2ebf44d9f20b322115b6736bbb1572b8b56dbc18bda9d4059bdf4beef3a61cb5`.

Recorder gaps, session `ses_e8fee8445ffe7EoETkpuyH3vF2`, 2026-10-24T22:40:16Z:
`rid1_aa7bdae60476ac4871f323d1fd12333e033463f0b238dcc9ce10b05238598c87`.

### CPU artifact provenance

[CHECK] [check-contract.sh](token-record-and-recovery/check-contract.sh), lines 1–386.
The corrected checker passed its normal run and an independent parent rerun.
The optimization-rejection test passed. The template fixture contained 45 prompt
tokens and 18 synthetic completion tokens. Those counts describe the fixture,
not a model-generated response.

Verified direct package metadata:

- [Torch 2.9.0](https://pypi.org/pypi/torch/2.9.0/json).
- [tokenizers 0.22.1](https://pypi.org/pypi/tokenizers/0.22.1/json).
- [Jinja2 3.1.6](https://pypi.org/pypi/Jinja2/3.1.6/json).

The environment contained 23 packages. Installed versions were checked against
PyPI metadata, and the runner prints them. Torch warned that optional NumPy was
unavailable. The probes did not use NumPy. A separate system-Python preflight
logged missing blake2 constructors, but its SHA-256 comparison succeeded.
The checker itself ran in the isolated Python 3.12.13 environment.

Earlier R1 rendering checks used Python 3.14.7 and Jinja2 3.1.6. They did not
execute a tokenizer, Torch, or a model. The final checker used Python 3.12.13.
Owned-file checks passed with ShellCheck 0.11.0, shfmt 3.14.1, typos 1.50.1, and
Ruff 0.16.6. The supplemental embedded-Python pass covered E9/F/I, not the complete
project Python ruleset.

The superseded checker hash before the optimization-guard correction was
`4e6122af266d7cee7dd23f4f96403b73b7da2bf843d9d7b6db80b312fde5cc3e`.
The final correction replaced an optimization-removable assertion with:

```python
if sys.flags.optimize:
    raise SystemExit("Assertions must be enabled")
```

The runner contains the exact hashes for every tokenizer/template asset and every
source file it executes. It checks each complete file before extracting functions
or indexing statements. A mock replaces the historical OpenAI client, and an
identity readout replaces the teacher head for the indexing fixture.

### Repository checks

The full repository runner passed 19 of 21 gates initially. Gitleaks flagged two
public tokenizer hashes, and one earlier report linked an expired LiveBench bundle.
The hashes matched the pinned assets. An exception now requires their exact values
and the exact checker path. Negative fixtures confirmed that other values or paths
still trigger detection. The full secret scan then passed.

The LiveBench citation now uses its stable page, with the inspected build names
recorded in that report. The full link recheck passed all 1,283 links across 706
unique URLs. Focused Markdown, spelling, duplication, local-fragment, and whitespace
checks passed after the edits. All 21 gate categories are satisfied across the
initial run and focused rechecks. Plain-English and AI-pattern reviews preserved
the technical terms, citations, and evidence limits.

[T]: #pinned-model-and-implementation-sources
[V-stop]: #pinned-model-and-implementation-sources
[V-chat]: #pinned-model-and-implementation-sources
[V-stream]: #pinned-model-and-implementation-sources
[SG]: #pinned-model-and-implementation-sources
[D]: #pinned-model-and-implementation-sources
[SPEC]: #pinned-model-and-implementation-sources
[LOSS]: #pinned-model-and-implementation-sources
[F]: #pinned-model-and-implementation-sources
[CACHE]: #pinned-model-and-implementation-sources
[M-storage]: #modal-and-storage-sources
[M-retry]: #modal-and-storage-sources
[M-lifecycle]: #modal-and-storage-sources
[M-alternatives]: #modal-and-storage-sources
[H]: #historical-source-and-memex-provenance
[CHECK]: #cpu-artifact-provenance
[approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6436010406
