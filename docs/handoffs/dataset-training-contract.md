# Handoff: finish the first dataset decision

Recorded on 2026-10-25. The user requested a new session because this one became
long and expensive. Resume the decision discussion without repeating the research.

## Start here

1. Resume this worktree and inspect its current Git status:
   `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/4-dataset-training-contract`.
   Its branch is `4-dataset-training-contract`. Preserve its uncommitted work.
2. Read `README.md`, `AGENTS.md`, and `CONTEXT.md` in that worktree.
   Read `docs/agents/issue-tracker.md` before tracker updates.
3. Open the [dataset decision], [first-round approval], [second-round approval],
   [third-round approval], [fourth-round approval], [fifth-round approval], and
   [sixth-round approval].
   These record the selected choices and pilot scope.
4. Controls 5–28 are selected, with pilot scope for mixture counting and the
   combined review process. The user selected self-hosted generation of the pinned
   target on Modal instead of uncertain third-party generation. The
   [approval of controls 27–28][seventh-round approval] also requires choosing a
   generation method that can satisfy the token-record and recovery contracts.
   Their evidence is in the completed
   [token-record and recovery research](../research/token-record-and-recovery-contract.md).
   Continue with the remaining dataset choices without reopening these approvals.
5. Continue four decisions per exchange. Explain each concept, technical effect,
   alternatives, trade-offs, and recommendation. Wait for the user's response.
6. Record explicit choices as they arrive. Finish when every resolution requirement
   in the dataset ticket has a selected answer and the user approves the complete contract.

Present explanations in chat using Markdown. For each control, explain the
concept, technical behavior, trade-offs, recommendation, and published drafter
practice. Cite the sources. Distinguish documented training choices, tool defaults,
example configurations, and undisclosed values. Identify the model and stage so
training sequence limits are not confused with generation input or output limits.
The full proposal table overwhelmed the user. Stay with the current four until
the user decides.

## Goal and tracker state

The active ticket is [Define the first dataset and per-turn training contract][dataset decision].
It is OPEN and assigned to `PhillipChaffee`. Its goal is a reproducible first
dataset recipe and an exact contract for each assistant-turn training example.

The [Wayfinder map] plans the first end-to-end custom drafter experiment.
Its destination is a buildable plan, not execution. The project exists for
learning and enjoyment. Negative or inconclusive results still count as findings.

The user approved the first decision round with:

> Yes, this all sounds good.

That reply approved the source, mixture, language, and conversation proposal.
It did not approve the later controls 5–8, spending, collection, or training.

## Approved data choices

| Control | Selected choice |
| --- | --- |
| Prompt source | OpenPerfectBlend |
| Natural-language coverage | English-first, with varied programming languages allowed |
| Task mixture | 40% code, 30% maths, 20% other STEM, 10% chat/instructions |
| Other STEM | Other science and engineering, separate from code and maths |
| Conversation shape | Coherent native multi-turn conversations alongside useful single-turn requests |
| Assistant history | Generate replies in order and use the new replies as later history |
| Incompatible follow-up | Keep the valid conversation prefix and stop if a source follow-up no longer fits |
| Training record | One generated assistant response with its exact input prefix |
| Supervision | Train on the current response while retaining preceding messages as context |
| Response variants | One regenerated version per source conversation, with one fresh reply per retained turn |
| Earlier reasoning history | Retain earlier reasoning with `clear_thinking=false` and match generation and replay inputs |
| Pilot mixture counting | Count retained assistant-response examples; report conversation and token shares separately |
| Task categorization rule | One primary category per current user request in context, based on the requested work rather than source labels |
| English-first eligibility | English primary instructions and intended natural-language answer, allowing code, notation, names, and quoted non-English material |
| Required context | Keep self-contained tasks and supplied context; exclude requests requiring unavailable artifacts or external actions |
| Pilot review | One combined annotation process for category, languages, context, and follow-up compatibility, with direct inspection and recorded reasons |
| Exact duplicates | Keep one copy of each complete ordered source conversation, preserving text and provenance |
| Prompt families | Keep whole conversations and known variants of the same underlying problem in one split |
| Data splits | Approximately 80/10/10 of prompt families for training, validation, and final test |
| Reproducible selection | Seed 42 with pinned inputs, stable ordering, and a saved selection/split manifest |
| Conversation-shape balance | No additional fixed single-/multi-turn quota for the measurement pilot; include both and report opening/follow-up counts |
| Turn limit | No extra turn-count cap; stop at source end, incompatible follow-up, failure, or selected resource limits |
| Incomplete responses | Save partial outputs, but use complete responses for the initial training control and retain earlier valid records |
| Retries | At most two retries for temporary failures, with one tracked retry layer and every attempt counted |
| Generation-pilot input cap | 65,536 locally rendered input tokens, preserving complete history |
| Generation-pilot output cap | 32,768 tokens per attempt, including reasoning and answer |
| Generation-pilot attempt cap | 50 target-generation attempts, including retries, from training-designated families |
| Generation-pilot aggregate caps | 500,000 accounted output tokens and a two-hour deadline, with reservations and counters preserved across resumes |
| Generation hosting | Run the pinned target ourselves on Modal, rather than use an uncertain third-party endpoint |
| Token records | Exact engine prompt/completion IDs, raw requests/outputs, traceable terminal events, and current-response ownership with the approved teacher labels |
| Resume and feature reuse | Durable admission and per-turn acceptance, persistent allowances/deadline, and compatibility-checked feature reuse |
| Generation-method selection | Require the runtime, recorder, storage, and orchestration together to satisfy controls 27–28; qualify them before collection |

Other existing choices remain:

- Fresh responses from the pinned GLM target, with max reasoning effort.
- Broad text coverage with a coding emphasis.
- Self-hosted generation on Modal replaces Munito-first/OrcaRouter-second qualification.
- Temperature one with top-p 0.95 for response generation, selected after this handoff.
- Temperature zero remains the initial evaluation control; this choice did not change it.
- Several bounded configuration pilots as the planning direction.

The source review uses `mlabonne/open-perfectblend` revision
`af60f3c18201652a83a93f46fcfee1b646ba3df7`.
The exact selection manifest and filtering procedure still need specification.

Retired proposals: Nemotron as the base, 30% chat with 20% maths and 10% STEM,
opening-request-only data, and one uncompared training run as the whole plan.

## Controls 5–8: selected choices and scope

The user approved the revised recommendations after selecting controls 5 and 7.
Their approval described control 8 as applying to the small training pilots.
Record that scope rather than infer an approved full-corpus weighting policy.
Response counting is also relevant to any later run using explicit mixture
percentages. Full-corpus use is neither approved nor ruled out.
Keep explanations in the chat and wait for choices before moving to the next group.
The [detailed decision report](../research/dataset-generation-and-mixture-controls.md)
explains each control's concept, technical behavior, trade-offs, and decision criteria.

### 5. Response-generation sampling policy

The user selected temperature one with top-p 0.95:

> Let's go with temperature one and top p ninety five.

Use this single sampling policy for response generation. The earlier proposed
temperature-zero comparison was not selected. Max reasoning effort remains approved.

The approved training loss remains untempered. Data generation and evaluation
sampling are separate controls. This choice does not change the initial evaluation
policy or approve collection, training, spending, or a total dataset size.

### 6. Earlier reasoning history

The user wants training to match deployed history behavior. The earlier
`clear_thinking=true` recommendation followed the pinned model card's chat guidance.
The current Z.ai Flash guide instead recommends false. Its standard API defaults
to true, while its Coding Plan preserves earlier reasoning by default.
Together's GLM-5.3/Flash guide recommends false for coding agents. Munito's
effective history policy remains unverified.

See the [current provider evidence](../research/hosted-provider-qualification.md#reasoning-history-guidance-checked-on-2026-10-25).
The selected value is false for the intended coding and multi-turn use.
The selected provider's actual behavior still requires confirmation. Preserve
complete earlier reasoning in later inputs and save each current response's
reasoning in its own record. Every new reply still uses max effort.

Retaining earlier reasoning makes intermediate details available at the cost
of longer inputs. Clearing it reduces input size but removes details found
only in those reasoning sections. The pinned GLM template defaults to false,
while its model card explicitly recommends true for chat.

This changes model conditioning, not just display. Generation, saved prefixes,
target replay, and evaluation must follow the selected policy.

### 7. Response variants

The user approved one regenerated version of each source conversation at the
selected temperature one/top-p 0.95 policy, with one fresh reply at each retained
turn. No extra variants within that policy are selected.

Additional variants explore more continuations of the same input, but reduce
distinct-input coverage at a fixed budget. Multi-turn variants create separate
histories whose follow-ups need review. Extra epochs reuse saved examples and
do not require more generations. Munito's `n > 1` support remains unverified.

### 8. Counting unit for the task mixture

For the pilot mixtures, apply 40/30/20/10 to retained assistant-response training
examples. Report conversation and token shares separately. This is the approved
counting unit, not a selected total dataset size.

Conversation counts give longer conversations more training examples. Response
counts match the selected per-turn record. Token-based shares control text volume
but give long answers more influence over category allocation. Actual training
exposure also depends on masks, sampled prediction positions, and repeated training.

The full training total is still open. The earlier small request/token ceilings
were measurement proposals, not a decision to exclude full OpenPerfectBlend.
Full-corpus collection and task balancing are separate: retaining all usable
records once preserves their natural mixture, while rebalancing needs selection,
repeated training visits, or explicit loss weights. Those mechanisms are unchosen.

## Controls 9–12: approved pilot review process

- Control 9, task classification: the user approved one primary category per
  current user request in context. Source labels alone do not define the task
  category. Use fixed category rules and record a short reason.
- Control 10, English-first eligibility: require English primary instructions and
  an intended English natural-language answer. Allow code, formulas, names, and
  quoted non-English material. Exclude tasks whose main requested output is another language.
- Control 11, required context: keep requests answerable from the supplied text.
  Exclude missing attachments, images, repository contents, or required live tool
  inputs. Preserve usable supplied context and treat embedded transcripts as input text.
- Control 12, follow-up review: manually review each pilot follow-up against the
  regenerated history before requesting its answer. Keep the valid prefix and
  stop when incompatible. Inspect uncertain cases before continuing.

The user approved starting with direct inspection and one shared annotation
format for the pilot candidate pool. Use code for structure and field validation.
Review task meaning against the actual input prefix, including retained reasoning.
Keep annotations separate from the target's generation input and save decisions.
An uncertain review result requires inspection, rather than an invented answer.

No full-corpus semantic filter is required by this approval. An automated reviewer
is a possible later implementation, with its model, accuracy checks, and call
allowance still open. Full-corpus size, multi-turn share, turn limits, and resource
allowances remain separate decisions.
The [implementation review](../research/openperfectblend-conversation-policy.md#what-the-public-preparation-paths-actually-check)
records the actual checks in DeepSpec, SpecForge, and Speculators. The pinned
blend has no language column. Direct samples contain Arabic-to-Italian and
Gujarati-to-Oriya tasks with English instructions. The combined pilot annotation
process is selected. No automated reviewer, review-call allowance, or bulk
filtering method is approved.

## Controls 13–16: approved

The user approved these recommendations with: "These all sound fine to me."

- Control 13, exact duplicates: remove exact copies of the complete ordered source
  conversation, ignoring source labels and record identifiers in that comparison.
  Preserve message text and roles, retain provenance for aliases, and keep
  conversations with different follow-ups. Broader similarity removal is unselected.
- Control 14, prompt families: keep all turns of a source conversation and known
  variants of the same underlying problem in one split. Use available identifiers,
  identical complete opening inputs, and pilot review of evident related cases.
  Missing parent identities prevent a guarantee of complete family recovery.
- Control 15, data splits: assign whole prompt families approximately 80/10/10 to
  training, validation, and final test. Report response, token, and category shares
  separately. Keep the final test out of configuration and checkpoint selection.
- Control 16, reproducible selection: use seed 42 with the pinned source and a
  stable input order. Save the actual selected identities and split assignments.
  Reuse that manifest across comparisons and preserve existing assignments when
  extending it. The selection seed does not make sampled generation deterministic.

## Controls 17–20: approved

The user approved these recommendations with: "Sounds good."

- Control 17, conversation-shape balance: impose no additional fixed single-/multi-turn
  quota in the initial measurement pilot. Include both usable shapes and report
  opening-response and follow-up-response counts by task category. This does not
  establish that the resulting balance is optimal for training or serving.
- Control 18, turn limit: retain compatible native turns until the source ends or
  a selected token, request, or time limit prevents continuing. Set no extra
  arbitrary turn-count cap. Preserve earlier context rather than silently trimming
  it to fit. Numerical limits still need selection before execution.
- Control 19, incomplete responses: save partial outputs and completion status,
  but use complete responses for the initial training control. Stop after a length
  cutoff or a failure not recovered by control 20. Retain earlier completed records.
  Report cutoff rates by category and length. Partial-prefix training remains a
  possible later explicit choice. Truncated tokens are not inherently invalid supervision.
- Control 20, retries: allow at most two retries per turn request for temporary
  rate/capacity failures or transport errors. Honor provider retry guidance and
  record every attempt. Do not retry spend limits, invalid requests, semantic
  rejection, or output-length cutoffs automatically. Use one retry layer, keep
  the input unchanged, and never splice partial attempts into a completed reply.

The retry count is the selected project ceiling, not the provider's required value.
Unknown token usage after an interrupted request remains unknown, not zero.
These choices do not select the numerical input/output, total-request, time,
or storage limits and do not select a full training total.

Sources checked for this round: [Munito completion and error events](https://docs.munito.ai/streaming),
[reasoning and output limits](https://docs.munito.ai/reasoning), and
[retry guidance](https://docs.munito.ai/errors).
The documented retryable statuses are rate-limit 429, 502, and 503. Spend-limit
429 is excluded. Stream termination alone does not establish successful completion.

## Controls 21–24: approved

The user approved these values with "sg" after the published-practice comparison.
Continue to include that comparison for every future control.
The [published-practice comparison](../research/training-data-temperature-and-size.md#published-practice-for-controls-2124)
records input/output/training-length distinctions, named tool defaults, and
published corpus sizes. The 32,768-token output proposal has a SpecForge reasoning
profile precedent. The 65,536 input, 50 attempts, and 500,000-token/two-hour
allowances are selected project ceilings without a directly matching published pilot.

- Control 21, generation-pilot input limit: 65,536 tokens in the complete rendered
  prefix, including earlier reasoning, replies, and template markers. Use the pinned
  local tokenizer and record provider-reported counts separately. Skip oversized
  opening inputs or stop at an earlier valid turn, without trimming history.
- Control 22, generation-pilot output limit: `max_tokens=32768` per attempt,
  covering reasoning and answer together. Keep max effort and the approved cutoff
  policy. Confirm that the qualified route accepts this allowance.
- Control 23, request allowance: at most 50 target-generation attempts across the
  measurement pilot, including retries. Draw from training-designated families.
  Spread requests across the task categories and both conversation shapes before
  spending the remainder on further turns. This does not promise 50 usable records.
- Control 24, aggregate allowance: 500,000 accounted output tokens and a two-hour
  collection deadline from the first request, including waits and retries. Stop at
  the first exhausted allowance. Reserve the per-attempt output maximum before
  launch and refund unused allowance after reported usage arrives. Retain the
  reservation for unknown usage. Preserve counts and deadline across resumes.
  Cancel active requests at the deadline and preserve their partial outputs.

These are selected text-collection limits for a generation pilot after provider
qualification. They do not select training sequence length, replay volume, GPU
budget, full-corpus size, automated-review calls, or provider-qualification costs.
The values are engineering starting points, not measured optima or completion guarantees.

The maximum declared local input count is `50 * 65536 = 3276800` tokens.
At Munito's published global standard rates, those inputs plus 500,000 outputs
give a token-price illustration of $0.650984. EU standard rates give $0.741520.
These calculations assume billed counts match the declared ceilings and include
neither replay nor training. They are not observed charges or a provider-tokenization guarantee.
At the documented sustained free base output rate, 500,000 tokens consume
33 minutes 20 seconds of output quota. This is not a wall-clock completion forecast.
[Model limits and prices](https://docs.munito.ai/models/zai-org-glm-5-3-flash) and
[rate rules](https://docs.munito.ai/rate-limits) were checked for this proposal.

## Controls 25–28: selected

The [Modal generation choice][modal-generation-choice] replaces the earlier
third-party qualification and uncertainty fallback proposals. The
[seventh-round approval] selects the researched token-record and recovery contracts
and makes them requirements for choosing the generation method.

- Control 25, generation hosting: the user selected running the pinned target
  ourselves on Modal. Do not spend time qualifying uncertain third-party endpoints
  for the selected generation path. Validate our own runtime, settings, reasoning
  history, completion handling, and limits before collection. The earlier proposed
  per-provider qualification allowances were not selected.
- Control 26, model matching: use our controlled pinned target for generation
  rather than accept unknown hosted/local differences. Pin the model revision,
  tokenizer, and template. Runtime revisions, precision, GPU arrangement, cost,
  and compatibility probes belong to the stack decision. Self-hosting does not
  prove runtime correctness or authorize deployment or spending. This hosting
  choice covers generation, not an automatic platform choice for every later stage.
- Control 27, token and supervision boundaries: require exact,
  unpadded engine prompt IDs and completion IDs for each turn, with traceable
  terminal evidence. Save raw requests, outputs, effective configuration, and
  non-secret identifiers. Preserve incomplete or unexplained captures for diagnosis,
  but exclude them from initial training. Parsed-text retokenization is not an
  authoritative fallback for this self-hosted collection. Supervise current-response
  positions while retaining earlier context. Preserve generated stop IDs by position,
  since padding shares an EOS ID. The prompt-supplied opening `<think>` remains
  context. DeepSpec's target emits the first completion token as the draft anchor,
  so effective draft losses start at its successor. The approved CE labels remain
  the replay teacher's argmax. If native vLLM capture is selected, explicitly use
  cumulative output with one choice, copy each snapshot, and replace rather than
  concatenate snapshots. Prove saved stream reconstruction against the terminal IDs.
- Control 28, resume and feature-cache reuse: separate logical
  turn identity from generation attempts, generation recipes, capture configurations,
  and training views. Use one owner for a persistent collection journal, with
  immutable attempt artifacts. Persist each attempt and its full reservation before
  decoding. Make each completed turn durable before admitting its successor.
  Resume from the retained prefix and preserve counts, unresolved reservations,
  retry limits, and the original deadline. Reconcile uncertain work before retrying.
  Retain at most one response per logical turn, without promising exactly-once GPU
  execution. Reuse raw features when their exact inputs and capture configuration
  match. Optimizer changes permit reuse; compatible masks or feature selections
  need only a new training view. Changed target computation, preceding tokens, or
  missing features need replay or numerical qualification. Storage selection and
  live recovery tests remain open. Modal Volume v1 is a provisional pilot candidate,
  not an approved or tested storage choice.

Published evidence for this round includes DeepSpec's one-token server probe,
Speculators' returned-token boundary masks and stable primary IDs, and the Kolibri
drafter's documented use of GLM-generated text with a different replay teacher.
The Kolibri example is background for the unselected external-text alternative.
These implementation examples do not validate our Modal runtime. The
[token-record and recovery research](../research/token-record-and-recovery-contract.md)
adds pinned source, Memex history, and repeatable CPU checks for the selected
contracts. It reproduced historical recovery failures and confirmed the inspected
token/indexing boundaries. Modal durability, live streams, and GLM numerical
behavior remain untested.

### Generation-method selection requirement

Assess the runtime, API/recorder, storage, and orchestration together. The selected
method must satisfy controls 27–28. Model support and readable text alone are
insufficient. Record each required capability, its supplying component, evidence,
and remaining qualification work. Reject an unmet requirement rather than weaken
the approved contract or substitute retokenized parsed text.

The [stack decision] owns this selection and capability comparison. The
[reuse decision] owns required adaptations. The [protocol decision] must put
bounded end-to-end qualification before collection, including interrupted attempts,
retained prefixes, unknown usage, persistent allowances, and cancellation.
No particular backend, API, storage product, or GPU spending budget is selected
by this requirement.

## Remaining dataset decisions after 25–28

- Training-pilot and full training-data ceilings, storage limits, and required resource inputs.
- Self-hosted runtime qualification and resource limits, coordinated with the stack decision.
- Treatment of historical generated data and artifact access, retention, and publication.

Seed 42 and the grouped 80/10/10 split are approved. The earlier opening-request
proposal used 50 requests, 4,096 input tokens, 8,192 output tokens per request,
and 250,000 output tokens overall. Controls 21–24 replace those unapproved length
and aggregate proposals to accommodate retained multi-turn reasoning.

Fifty requests is not the full training corpus or automatically fifty per
sampling policy. A source conversation can require several generation requests.
Four comparative training runs is an illustration, not an approved run count.

## Boundaries with other decisions

| Ticket | Responsibility |
| --- | --- |
| [Choose the training stack and compute setup][stack decision] | Generation-method capability against controls 27–28, runtime, hardware, precision, audited GPU dependencies, and resource feasibility |
| [Select prior code and artifacts for the first experiment][reuse decision] | Reusable implementations, recorder/adapter repairs, and historical artifacts |
| [Define the broad-capture and ELSI comparison protocol][feature decision] | Analysis subset, feature search, candidate shortlist, and matched feature comparisons |
| [Define the first-run protocol and evidence][protocol decision] | Overall sequence, measurements, stopping rules, checkpoint selection, and implementation handoff |

The current session did not claim or resolve those tickets. Recheck their current
owners before coordinating work. Keep the dataset decision focused on its own
resolution requirements.

## Technical baseline to preserve

The [model, feature, and loss contract][model approval] is already approved.
Its complete specification is in `docs/research/first-drafter-recommendation.md`.
Use `docs/target-contract.md` and `UPSTREAMS.toml` for exact integration boundaries.

- Target/tokenizer: `zai-org/GLM-5.3-Flash` at
  `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`.
- Five dense draft layers, eight bidirectional input rows, and eight proposed successors.
- Initial direct feature window: 2,048 positions.
- Initial ordered context features: raw means `M20,M28,M32,M36,M40,M44`.
- Separate raw teacher state `M45`, followed by frozen final RMSNorm exactly once,
  then the normalized teacher state and frozen output head.
- Rank-256 Markov correction, confidence training, and initially fixed verification length eight.
- Untempered approved loss, fresh draft initialization, and copied frozen target components.
- Broad analysis capture and six-/seven-feature comparisons are approved directions,
  with exact candidate sets and comparison budgets still open.

The ordinary returned final target state is already normalized. It is not raw
M45. Pooled analysis statistics are not tokenwise training features. ELSI selects
context features, not the drafter's layer count.

## Research conclusions that prevent repeated work

### OpenPerfectBlend and conversation history

The source schema is `conversations: [{from, value}]` plus `source`.
It has no native task-category, language, parent-ID, or turn-count fields.
Source labels are imperfect task proxies, even for coding-labeled components.

A non-random 300-row sample contained 257 single-exchange rows, 34 multi-turn
rows, and nine user-only rows. All sampled multi-turn rows came from UltraChat
or Arena. The parent independently reproduced the counts at the same response
revision. These are not corpus-wide percentages or a full semantic audit.

DeepSpec, SpecForge, and Speculators have sequential regeneration loops that
replace assistant replies and reuse the new replies as history. Original user
follow-ups remain unchanged. The loops do not establish follow-up compatibility.
One sampled story introduces Lena in the old answer, then later users name her.
A fresh answer can introduce someone else.

DeepSpec marks assistant spans across a whole conversation. Speculators writes
one completion-only row per generation. Current SpecForge also supports per-turn
reasoning records. A last-response supervision mask still permits multi-turn context.

The published GLM drafter card confirms regenerated OpenPerfectBlend but does
not disclose its exact regeneration/history/mask policy. Original EAGLE-3 and
Qwen DFlash disclosures leave their exact regeneration history unresolved.
A DFlash author separately reports multi-turn Llama training. No controlled
single-turn-versus-multi-turn training comparison was found in the bounded review.

### Generation, replay, and provider limits

Target replay receives fixed saved tokens and has no sampling temperature.
One fitting sequence or batch can expose states from all target blocks in one
forward pass. All 45 blocks still execute, and retaining more states costs memory,
transfer, and storage. Replay/generation speed and cost ratios are unmeasured.

Munito's reviewed free base rates were 20 requests, 100,000 input tokens, and
15,000 output tokens per minute, shared per organization/model. Reasoning counts
inside output tokens. These are documented rates, not account qualification or
measured collection throughput. Recheck mutable limits before eventual use.

Free eligibility, exact target identity, precision/template, original token IDs,
and `n > 1` remain unverified. Munito returns reasoning in `message.reasoning`.
The GLM template consumes `reasoning_content` or inline thinking text. An adapter
must preserve the chosen history and token contract rather than copy field names blindly.

Text can be replayed consistently under the pinned local target without proving
that it reproduces a provider's unknown internal states. The user has not approved
an unknown-provider fidelity fallback. Qualification remains a separate required choice.

## Read detailed evidence only when its question arises

All paths below are relative to the handed-off worktree.

| Question | File |
| --- | --- |
| Current data choices, multi-turn format, masks, and prior recipes | `docs/research/openperfectblend-conversation-policy.md` |
| Generation temperature versus loss/evaluation temperature, and unchosen full size | `docs/research/training-data-temperature-and-size.md` |
| Broader pilot sequence, reuse, controls, and ownership | `docs/research/configuration-pilot-plan.md` |
| Munito/OrcaRouter qualification, quotas, and fidelity gaps | `docs/research/hosted-provider-qualification.md` |
| Hosted text, replay, feature capture, and storage arithmetic | `docs/research/hosted-generation-and-feature-capture.md` |
| Exact engine tokens, terminal events, durable recovery, and feature reuse | `docs/research/token-record-and-recovery-contract.md` |
| OpenPerfectBlend component accounting and historical Nemotron proposal | `docs/research/opb-components-and-nemotron-license.md` |
| Dataset comparison background | `docs/research/open-dataset-selection.md` |
| Data scaling and repeated training evidence | `docs/research/drafter-data-scaling.md` |
| ELSI experiments, training-disclosure limits, and EAGLE-3 index conventions | `docs/research/elsi-evaluation-review.md` |
| Plain explanations and runnable arithmetic | `docs/learning/guides/pilot-controls-and-metrics.html` |
| Replay input and next-token alignment | `docs/learning/lessons/0002-score-a-saved-response.html` |
| Learning feedback and presentation preferences | `docs/learning/NOTES.md` |

Earlier reasoning-mode and target-workload evidence is in
`docs/research/dspark-data-and-reasoning.md`,
`docs/research/thinking-mode-drafter-acceptance.md`, and
`docs/research/glm-training-and-workload-focus.md`.
The source and max-effort choices are settled, so these are background references.

Read `docs/agents/coding.md` before project-code analysis or changes.
Read `docs/learning/AUTHORING.md` before revising lessons or worked examples.
Reuse the existing examples and shared glossary. The user reports understanding
replay and top-p mechanics. Later topics still need discussion.
The transcript's "Roppy" meant replay, not RoPE.

## Worktree and recovery state

The handed-off branch HEAD is `0120409b5003a187ac760391345a630fcf1fdc5a`.
It was rebased onto the authoring, terminology, and coding-rule updates.
The main checkout is also on `main` at that commit in the last local check.
Older notes describing an unborn main checkout are obsolete.

The accumulated edits are unstaged or untracked. No authored commit, push, or PR
was created in this session. Before this handoff file, 28 paths were dirty:
eight tracked modifications and twenty untracked files. Use current Git status
as the inventory, including this new handoff.

The changes include twelve new research reports, two learning pages, six runnable
teaching scripts, and updates to the glossary, navigation, notes, and related
technical prose. Preserve the full working tree when resuming.

Two recovery stashes remain:

| Snapshot | Exact object ID |
| --- | --- |
| Before the first protected rebase | `edbbcddb8cffdeecdee50d547380128d5b7f9eeb` |
| Checked guideline update before the second rebase | `418a3ccb016bf02482d2d676e79349f105744d0f` |

The parent verified all 24 files from the refresh snapshot after restoration.
Later research, teaching, and approval edits came afterward. These stashes are
not backups of the latest complete working tree. The current files are newer.

Other sessions own `mhc-numerical-walkthrough`, `repository-setup-playbook`, and
`software-factory-prompts`. The mHC owner controls lesson 0001, shared CSS,
animations, and its tests. Inspect current worktree claims before overlapping edits.

The worktree's `upstream/deepspec` directory was empty during the last source review.
The complete pinned checkout was read at
`/Users/phillipchaffee/git/glm-5.3-flash-drafter/upstream/deepspec`.
Its HEAD matched `005e03b81cec38b7da6399833d609ee89a2587f2` and it was clean.
Before execution that needs the submodule, follow the repository setup instructions
for the working worktree. Preserve pinned reference snapshots.

All research agents and validation jobs from this session finished.
If a new fact requires delegation, the user's latest instruction was native
`general` subagents using the current inherited model. This superseded the older
model note for this work. The previous nested-harness/model-override detour is resolved.

## Verification already completed

- An earlier full 21-gate run passed 20 gates. Four existing GitHub URLs returned
  HTTP 503, and all four passed targeted retries. No check was weakened.
- The final research-document sweep passed 180 links across 132 unique URLs.
- Nine reference-checking tests and their coverage gate passed. The package had
  100% line and branch coverage in the recorded run. This does not measure GLM behavior.
- Pinned-reference checksums, Markdown, spelling, duplication, whitespace, and
  numerical teaching checks passed.
- The later approval-only edits passed focused Markdown, spelling, local-link/fragment,
  and whitespace checks. They changed no model code.
- Learning pages were inspected at 1280×900 and 390×844, including keyboard access.
- A CPU fixture exercised inspected DeepSpec/Speculators functions with mocked
  responses. It confirmed history reuse, unchanged follow-ups, and completion-only masks.
- The token-record checker used the pinned tokenizer/template and hash-verified
  extracted DeepSpec and historical recorder functions. It passed after an
  optimization-guard correction, including an independent parent rerun. It
  confirmed positional EOS handling and successor indexing, and reproduced the
  historical duplicate/skip and lost-prefix failures. Its stream fixture is
  synthetic. The report records exact versions, results, and extraction limits.
- The token-record closeout passed 19 gates initially. Two public tokenizer hashes
  needed an exact-value/exact-path secret-scan exception, and an earlier report
  needed a refreshed LiveBench citation. Negative fixtures confirmed that the
  exception preserves detection for other values or paths. The secret-scan recheck
  passed. The full link recheck passed all 1,283 links across 706 unique URLs.
  Focused prose and whitespace checks passed. All 21 gate categories are satisfied
  across the initial run and rechecks.

No provider inference, model-weight execution, target capture, training, GPU test,
or performance comparison ran. Placeholder token IDs in the earlier fixture do
not establish GLM token alignment. The newer tokenizer checks do not establish
live engine capture, GLM logits, or Modal durability. The `.venv` is the CPU bootstrap/development
environment, not a qualified GPU training environment.

Run checks appropriate to subsequent edits. Run the full repository gates from
the worktree root when required for the completed change:

```sh
.venv/bin/python -m glm_flash_drafter
bash -c 'lychee() { command lychee --max-concurrency 4 "$@"; }; export -f lychee; export PATH="$PWD/.venv/bin:$PATH"; ./run-gates.sh'
git diff --check
```

## Optional prior-run artifacts

The repository reports and tracker records contain the findings needed to resume.
Use these scratch artifacts only for a specific evidence or rendering question:

- `/tmp/opencode-scratch/glm-5.3-flash-drafter/continue-67218/` contains the three
  research briefs under `opb-conversations/`, `dspark-conversations/`, and
  `eagle-conversations/`, plus `check_conversation_flow.py` and posted comment bodies.
- `/tmp/opencode-scratch/glm-5.3-flash-drafter/wayfinder-14182/guideline-editor/INTEGRATION-RESULT.md`
  indexes the rendering and arithmetic evidence. The latest render label is
  `learning-review-corrections`.

Create a new session-owned scratch directory for new outputs.

## Finish the ticket

After the remaining choices are settled, assemble one complete selected data
contract for the user's final review. Resolve every requirement in the ticket
body, including identities, masks, limits, access, and historical-data treatment.
Keep recommendations and untested behavior explicitly separate from approvals.

Once the user approves that complete contract, post a resolution comment.
Close the dataset ticket with reason `completed`.
Add a named pointer to the map's Decisions so far.
Read the latest map before editing it so concurrent changes survive.
Implementation belongs to the subsequent specification/build workflow.

The accumulated work remains uncommitted. Repository pushes and worktree cleanup
were not part of the handoff request. Preserve the files for the resumed session.

[dataset decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4
[first-round approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6396369039
[second-round approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6397222203
[third-round approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6397857074
[fourth-round approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6397965477
[fifth-round approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6398063289
[sixth-round approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6404497538
[modal-generation-choice]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6434100386
[seventh-round approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6436010406
[Wayfinder map]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/2
[stack decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/5
[reuse decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/6
[feature decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/9
[protocol decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/7
[model approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/3#issuecomment-6383354884
