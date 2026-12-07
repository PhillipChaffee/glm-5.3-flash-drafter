# OpenPerfectBlend conversation policy and task mixture

Evidence reviewed on 2026-10-25 for the [dataset decision][decision].
The user selected OpenPerfectBlend and English-first requests in the
[first decision round][round-one]. After the source review, they
[approved the mixture and conversation direction][round-one-approval].

## Approved source, language, and mixture

OpenPerfectBlend replaces the earlier Nemotron recommendation. The reason is its
published drafter precedent and the project's research purpose. English-first
describes natural-language requests, independently of programming-language coverage.

The approved allocation is:

| Task category | Approved share |
| --- | --- |
| Code | 40% |
| Maths | 30% |
| Other STEM | 20% |
| Chat/instructions | 10% |

These weights replace the earlier proposal that gave chat/instructions 30%.
The pilot mixture counts retained assistant-response examples. Full-corpus
collection and weighting remain open. Coherent native multi-turn conversations
and useful single-turn requests are both included.
Assistant replies are regenerated sequentially, with per-turn supervision.

## Assessment of the task mixture

This allocation is a reasonable starting hypothesis for a technical workload.
It gives coding the largest share and keeps general chat represented. No
reviewed result establishes these exact percentages as optimal for our target.

Task category and conversation length are separate controls. A multi-turn
debugging conversation still counts as coding. A low chat share does not
require dropping multi-turn history from the coding, maths, or STEM examples.
Coding and maths prompts also contain instructions, so this allocation does not
remove instruction-following examples from the other categories.

Lower coverage can reduce drafter acceptance on underrepresented tasks. With
correct exact verification, the target's output distribution remains the same.
The trade-off concerns acceleration rather than retraining the frozen target's
skills. Our verifier still needs the required implementation checks.
[Speculative decoding correctness][exact-speculation]

The TAPS study illustrates the domain trade-off with a different target and
drafter. At temperature zero, its maths-trained EAGLE-2 reports acceptance length
5.28 on MATH-500 and 2.54 on MT-Bench. Its chat-trained version reports 3.81
and 3.57 respectively. These are published measurements, not our results or
an isolated test of the approved four-category mixture. [TAPS Table 1][taps]

Prompt shares also differ from generated-token shares and training exposure.
Longer responses and repeated turns can change the number of supervised positions.
The final recipe needs an explicit counting unit and separate reports of
selected examples, generated tokens, and training exposure.

## OpenPerfectBlend already contains multi-turn conversations

The pinned source schema has two fields: `conversations` and `source`.
Each conversation contains ordered messages with `from` and `value` fields.
The sampled `human` and `gpt` roles map to user and assistant messages.
A conversation-shaped row can still contain only one exchange.
[Pinned dataset card][opb-card]

The original statistics endpoint returned HTTP 500. The public mirror supplied
statistics and rows with revision `af60f3c18201652a83a93f46fcfee1b646ba3df7`.
Both repository metadata responses reported that same revision. This establishes
the reported snapshot, not an independent comparison of every source file.
[Source metadata][opb-metadata] · [Mirror metadata][mirror-metadata]

The structural audit covered 300 rows: indices 0–199 and 10000–10099.
The third block followed an initial sample without an Arena multi-turn example.
This is a convenience sample, not an estimate of whole-corpus proportions.

| Observed row structure | Rows in the sample |
| --- | --- |
| One user/assistant exchange | 257 |
| Multiple alternating user/assistant exchanges | 34 |
| User request without an old assistant reply | 9 |

All 34 sampled multi-turn rows came from UltraChat or Arena.
All 32 sampled UltraChat rows were multi-turn, as were two of 13 Arena rows.
The sampled coding and maths source rows were generally single-exchange records.
UltraInteract's upstream multi-turn environment description does not establish
multiple outer chat turns: all 72 sampled blend rows had one outer exchange.
[Rows 0–99][rows-first] · [Rows 100–199][rows-second] · [Rows 10000–10099][rows-third]

The mirror's whole-split statistics report a median of two messages per row,
a mean of 2.60897, and a maximum of 72. Its coarse histogram combines short
single-turn and multi-turn rows. It does not give a role-validated multi-turn
count. The sampled 34 rows must not become a corpus-wide percentage claim.
[Whole-split statistics][opb-statistics]

Two inspected examples show what needs review. An UltraChat story introduces
Lena only in the old answer, then later user requests refer to her by name.
An Arena programming conversation asks which of the previously listed advantages
matters most. New answers can change those names or lists.
[Story example][story-row] · [Programming example][programming-row]

Some opening requests also depend on absent context. One AutoIF example starts
with a request for more slides without supplying the earlier slides.
A user-only row can instead be complete and suitable for fresh generation.
Role structure alone does not settle input usability.
[Missing-context example][slides-row] · [User-only example][prompt-only-row]

### The requested category mixture needs classification

OpenPerfectBlend supplies source labels, not code/maths/STEM/chat partitions.
It has no domain or language field. Specialist source names are imperfect
proxies: sampled coding-source rows include noncoding puzzles, while other
sources contain coding requests.

The agreed STEM category covers other science and engineering after separating
code and maths. This prevents overlap with those two categories. The user approved
one primary category per current user request in context, based on the requested
work. The user approved combined annotations with direct inspection for the pilot.
Bulk automation remains open. Pilot mixtures count retained assistant responses.

English-first filtering must inspect the requested task as well as its wrapper.
One sampled English instruction asks for translation between two other languages.
The source label alone cannot implement the selected language direction.
[Translation example][translation-row]

## What other drafter projects do

Published training choices and inspected framework behavior provide different
evidence. A framework's generator does not establish the exact command used
for every checkpoint trained with that framework.

| Project | Published training evidence | Inspected handling of conversation history |
| --- | --- | --- |
| SpecForge / SpecBundle EAGLE-3 | About 1.4M target-regenerated OpenPerfectBlend conversations and two training epochs | The generator replaces each assistant reply in order and uses the replacements in later history. It retains the source user follow-ups. [Paper][specforge-paper], [generator][specforge-generation] |
| DeepSpec DSpark | Target-regenerated OpenPerfectBlend for the Qwen/Gemma comparison drafters | Its generator uses the same sequential replacement pattern. Whole-conversation preparation marks assistant spans across the conversation. [Paper][dspark-paper], [generator][deepspec-generation], [parser][deepspec-parser] |
| Red Hat GLM-5.3-Flash DSpark | Regenerated OpenPerfectBlend at temperature one with mixed low/high/max effort | Its training source, Speculators, includes a sequential generator with one completion-only training row per generation. The card does not establish that generator's use or the run's exact history policy. [Card][glm-drafter], [generator][speculators-generation] |
| Original EAGLE-3 | Target-regenerated ShareGPT and UltraChat | Its trainer accepts whole conversations and masks instruction positions. The inspected disclosure does not resolve how earlier assistant replies were regenerated. [Paper][eagle-paper], [loader][eagle-loader] |
| DFlash | Qwen recipes use target-generated Nemotron and coding data. An author separately reports Llama training on multi-turn ShareGPT/UltraChat data | The Qwen papers/cards do not specify first-turn versus cumulative-history regeneration. The separate Llama report establishes multi-turn training precedent, not its complete data contract. [Paper][dflash-paper], [author report][dflash-multi-turn] |

These sources support multi-turn inclusion. The bounded review did not find a
controlled single-turn-versus-multi-turn training comparison at equal budget.
Multi-turn benchmark results and larger-corpus gains do not isolate that effect.

SpecForge compares original versus regenerated OpenPerfectBlend responses and
reports higher acceptance on nearly every benchmark and 5.3% higher average throughput.
That comparison supports target-response regeneration. It does not show that
additional conversation turns caused the gain. [Regeneration study][specforge-ablation]

## How sequential response regeneration works

Consider an illustrative source conversation with user requests `U1`, `U2`, and
`U3`, each followed by an old assistant answer. The inspected generators keep
those user requests and replace the assistant answers:

```text
Request 1: U1                         -> new reply R1
Request 2: U1, R1, U2                 -> new reply R2
Request 3: U1, R1, U2, R2, U3         -> new reply R3
```

Later requests use the target's new replies as context. This gives the drafter
examples of the target answering follow-ups under a growing conversation history.
Each user request requires another generation request in these plain-text paths.
Conversation counts therefore differ from API request counts.

The user follow-ups stay unchanged. Suppose `U2` asks for the second approach,
but `R1` contains only one. Both inspected loops still submit `U2`.
Neither loop establishes that the follow-up still makes sense after replacement.
[DeepSpec loop][deepspec-generation] · [Speculators loop][speculators-generation]

For the selected corpus, retain a later turn only when it remains meaningful
under the regenerated history. If it does not, stop at the valid conversation
prefix. The exact review/filter procedure is part of the remaining data contract.
This policy does not require inventing new user follow-ups.

## Multi-turn context and per-turn supervision are compatible

A supervision mask selects positions that contribute to loss. It does not hide
the preceding conversation from the target or drafter. The approved per-turn
record can therefore contain a complete multi-turn prefix while supervising
only the current response.

The following example uses message-level mask labels for explanation:

```text
Record for R1: U1, R1
Loss labels:    0   1

Record for R2: U1, R1, U2, R2
Loss labels:    0   0   0   1

Record for R3: U1, R1, U2, R2, U3, R3
Loss labels:    0   0   0   0   0   1
```

Each new reply contributes in its own record. Earlier replies remain visible
context in subsequent records without repeatedly receiving loss there.
These labels are illustrative, not token-level masks or an executed alignment test.

Speculators implements this structure with returned prompt and completion token
IDs. Its mask is zero over the prompt and one over the completion.
The generator requires token-ID export from the endpoint, which remains
unverified for the proposed hosted provider. [Boundary rows][speculators-boundaries]

DeepSpec instead writes one regenerated conversation and marks assistant spans
across that row. SpecForge supports whole-conversation supervision and optional
last-turn-only supervision. Its current reasoning-data workflow explicitly
expands one conversation into per-turn records with preceding context.
[DeepSpec parser][deepspec-parser] · [SpecForge expansion][specforge-expansion] ·
[SpecForge preparation guide][specforge-preparation]

## Reasoning history needs an explicit GLM policy

The pinned GLM template reads `reasoning_content` or inline thinking text.
Its `clear_thinking` setting controls whether reasoning from earlier turns
remains in a later input. The template defaults to false, while the model card
recommends explicit true for chat. The current assistant response keeps its
reasoning when the completed conversation is rendered.
[Pinned template][glm-template] · [Model guidance][glm-guidance]

This creates a reason to save each generation's exact prefix and response.
Rendering the completed conversation once with history clearing can remove
reasoning that appeared in earlier generation records. A single final render
does not automatically preserve every earlier training example.

The upstream scripts differ here. DeepSpec stores separate reasoning under
`thinking`, which the GLM template does not consume. Speculators retains returned
completion IDs but omits separate `reasoning_content` from later message history.
Its inline `content` can still contain reasoning. Current SpecForge's structured
workflow keeps current reasoning and removes earlier reasoning from later records.
[DeepSpec fields][deepspec-generation] · [Speculators response handling][speculators-boundaries] ·
[SpecForge expansion][specforge-expansion]

These implementation choices do not select our history policy. The GLM adapter
must preserve the declared generation prefix, field mapping, and supervision
boundaries. Copying a generic generator does not establish that agreement.

The user later selected `clear_thinking=false` to match coding and multi-turn
deployment guidance. Preserve complete earlier reasoning in later inputs and
each response's reasoning in its own training record. Provider adherence remains
unverified. See the [current hosted guidance](hosted-provider-qualification.md#reasoning-history-guidance-checked-on-2026-10-25).

## Approved conversation and regeneration direction

Include coherent native multi-turn conversations alongside useful single-turn
requests. Preserve the selected task mixture independently of turn count.
Requiring every example to be multi-turn can discard useful code and maths
material. Its retained category coverage is unmeasured.

Regenerate assistant replies in order, using the new replies as history.
Keep each generated response with its exact input prefix and current-response
supervision mask. Stop at a valid prefix if a source follow-up no longer fits.
Keep related turns together when assigning training and held-out splits.

The user's approval replaces the earlier opening-request-only recommendation.
The choice matches their intended interactive workload and has published
implementation precedent. It does not claim a measured acceptance advantage.
The multi-turn share and turn limits still need decisions. Retained earlier
reasoning and response-counted pilot mixtures are selected. Full-corpus
collection and weighting remain open.

## What the public preparation paths actually check

The user asks how to implement controls 9–12 without excessive preparation work.
The inspected OpenPerfectBlend paths provide format conversion and regeneration.
They do not provide the proposed four-category classifier or a semantic reviewer
for ordinary user follow-ups.

| Source | Inspected behavior | Limit of the evidence |
| --- | --- | --- |
| DeepSpec | Downloads the blend, adds row IDs, splits it, converts roles, and checks message structure. Generation reuses fresh replies and unchanged user follow-ups. | The inspected path has no language classifier, missing-context reviewer, or semantic follow-up check. [Preparation][deepspec-split], [generation][deepspec-generation] |
| SpecForge | Its PerfectBlend preset uses the ShareGPT role conversion. The generator replaces assistant replies sequentially. | These paths do not implement our task quotas or English-first semantic rule. [Preparation][specforge-preparation-source], [generation][specforge-generation] |
| Speculators | Its OpenPerfectBlend preset has no dataset-specific filter. The generator checks usable inputs and outputs and records per-generation masks. | Its separate language flag reads an existing field. Tool-result checks do not establish ordinary follow-up compatibility. [Registry][speculators-registry], [generator][speculators-generation] |
| Red Hat GLM drafter | The card reports excluding empty loss masks and applying a sequence cap. | The card does not disclose a classifier or the proposed semantic checks. Framework support does not establish the exact preprocessing used for this run. [Card][glm-drafter] |

The Speculators `--language-filter` flag compares `row.get("language")` with the
requested value. It does not detect language from text. For unannotated rows
with our pinned source schema, selecting `EN` skips every row because that field
is absent. The OpenPerfectBlend preset does not supply a replacement field.

These findings concern the cited public paths, not every private preprocessing
step used by their authors. They do not establish that our extra checks improve
drafter acceptance. Task classification implements our chosen custom mixture.

### Direct multilingual evidence

The review repeated the existing three 100-row sample requests. Their reported
revision remained `af60f3c18201652a83a93f46fcfee1b646ba3df7`, and their schema still
contained only `conversations` and `source`.

Row 122 contains the instruction:

> You are given a sentence in Arabic. Your job is to translate the Arabic sentence into Italian.

The prompt includes Arabic sentences and Italian examples. Row 120 requests
Gujarati-to-Oriya translation. These are multilingual tasks with English
instructions. They establish non-English task content, not a corpus-wide language
distribution. A detector that labels only the instruction as English misses
the requested answer language. [Arabic/Italian example][arabic-italian-row] ·
[Gujarati/Oriya example][gujarati-oriya-row]

### Approved pilot implementation for controls 9–12

The user approved this pilot-first process after reviewing the implementation
and its additional work. Full-corpus automation remains a separate choice.
The annotations record decisions, not a proof of perfect semantic filtering.

Use deterministic code for structure, required fields, roles, and configured
token limits. Category, intended answer language, and contextual completeness
require interpretation. A rule that searches for a word such as image cannot
establish whether an image is needed.

For a small pilot, inspect candidate inputs directly and save annotations.
Use one annotation format for the task category, instruction and requested-answer
languages, context status, and follow-up status. Keep a short reason and allow
an uncertain result. Preserve the source text separately from these annotations.

If automated review is selected, one combined reviewer request can cover these
questions for each candidate user turn. Supply only the actual preceding history
and current request, not future answers. A later turn needs its regenerated
history, including the approved retained reasoning. Its source-history review
alone cannot establish compatibility after regeneration.

Check the returned format and allowed labels with code. Review uncertain outputs
and a sample of accepted and rejected cases. A model's own confidence score does
not establish accuracy. Preserve reviewer instructions, model identity, decisions,
and corrections for reproducibility.

Keep reviewer instructions and labels out of the target-generation input.
If a follow-up is incompatible, retain the valid prefix and stop. An automated
reviewer remains a proposed extra operation, not an implemented or proven component.
Its calls consume input/output tokens and quota, including potentially long reasoning history.
The reviewer model, evaluation sample, and bulk review policy remain unselected.

## Verification boundary

Three read-only research threads inspected dataset structure and drafter recipes.
The parent also inspected the key generation loops, the pinned GLM template,
and the DFlash author's multi-turn report.
The parent independently repeated all three sample requests and reproduced
the 300-row counts with the same response revision.

A local CPU fixture exercised the inspected DeepSpec and Speculators functions
with synthetic in-memory responses. Both produced three requests with one,
three, and five messages. Both reused generated replies and retained the source
follow-up unchanged. Speculators produced three completion-only mask records
and omitted separate reasoning fields from later history.

The fixture compiled only the inspected function definitions and substituted
in-memory clients. It used placeholder token IDs, not a model tokenizer.
It did not call an endpoint, execute inference, or establish GLM token alignment.
The dataset checks retrieved public samples and metadata, without downloading
the full corpus. No training or single-/multi-turn performance comparison ran.

[decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4
[round-one]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6396108007
[round-one-approval]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6396369039
[exact-speculation]: https://proceedings.mlr.press/v202/leviathan23a.html
[taps]: https://arxiv.org/html/2603.27027v1#Sx4.T1
[opb-card]: https://huggingface.co/datasets/mlabonne/open-perfectblend/blob/af60f3c18201652a83a93f46fcfee1b646ba3df7/README.md
[opb-metadata]: https://huggingface.co/api/datasets/mlabonne/open-perfectblend?expand=sha
[mirror-metadata]: https://huggingface.co/api/datasets/dekangli/open-perfectblend?expand=sha
[opb-statistics]: https://datasets-server.huggingface.co/statistics?dataset=dekangli%2Fopen-perfectblend&config=default&split=train
[rows-first]: https://datasets-server.huggingface.co/rows?dataset=dekangli%2Fopen-perfectblend&config=default&split=train&offset=0&length=100
[rows-second]: https://datasets-server.huggingface.co/rows?dataset=dekangli%2Fopen-perfectblend&config=default&split=train&offset=100&length=100
[rows-third]: https://datasets-server.huggingface.co/rows?dataset=dekangli%2Fopen-perfectblend&config=default&split=train&offset=10000&length=100
[story-row]: https://datasets-server.huggingface.co/rows?dataset=dekangli%2Fopen-perfectblend&config=default&split=train&offset=148&length=1
[programming-row]: https://datasets-server.huggingface.co/rows?dataset=dekangli%2Fopen-perfectblend&config=default&split=train&offset=10065&length=1
[slides-row]: https://datasets-server.huggingface.co/rows?dataset=dekangli%2Fopen-perfectblend&config=default&split=train&offset=10&length=1
[prompt-only-row]: https://datasets-server.huggingface.co/rows?dataset=dekangli%2Fopen-perfectblend&config=default&split=train&offset=33&length=1
[translation-row]: https://datasets-server.huggingface.co/rows?dataset=dekangli%2Fopen-perfectblend&config=default&split=train&offset=50&length=1
[arabic-italian-row]: https://datasets-server.huggingface.co/rows?dataset=dekangli%2Fopen-perfectblend&config=default&split=train&offset=122&length=1
[gujarati-oriya-row]: https://datasets-server.huggingface.co/rows?dataset=dekangli%2Fopen-perfectblend&config=default&split=train&offset=120&length=1
[deepspec-split]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/download_and_split.py#L107-L161
[specforge-preparation-source]: https://github.com/sgl-project/SpecForge/blob/d2b4622c4a9ee2315ae6023323adf733e43f6f69/scripts/prepare_data.py#L530-L675
[speculators-registry]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/data_generation/configs.py
[specforge-paper]: https://arxiv.org/html/2603.18567v1#S6
[specforge-generation]: https://github.com/sgl-project/SpecForge/blob/d2b4622c4a9ee2315ae6023323adf733e43f6f69/scripts/regenerate_train_data.py#L191-L241
[specforge-ablation]: https://arxiv.org/html/2603.18567v1#S7.SS1
[dspark-paper]: https://arxiv.org/html/2607.05147v1#S4.SS1
[deepspec-generation]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/generate_train_data.py#L106-L144
[deepspec-parser]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/data/parser.py#L68-L144
[glm-drafter]: https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark-preview/blob/1972f1f0ebb5c1219e0a1f3344d642c857f5dfb4/README.md#L40-L86
[speculators-generation]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/scripts/response_regeneration/script.py#L533-L627
[speculators-boundaries]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/scripts/response_regeneration/script.py#L441-L530
[eagle-paper]: https://arxiv.org/html/2503.01840v3#S4
[eagle-loader]: https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/traineagle3/main.py#L66-L157
[dflash-paper]: https://arxiv.org/html/2602.06036v2#S5
[dflash-multi-turn]: https://github.com/z-lab/dflash/issues/3#issuecomment-3752991077
[specforge-expansion]: https://github.com/sgl-project/SpecForge/blob/fddcb4ad37733a821708170df28cac2f7bb6ea05/scripts/expand_reasoning_conversations.py#L105-L151
[specforge-preparation]: https://github.com/sgl-project/SpecForge/blob/fddcb4ad37733a821708170df28cac2f7bb6ea05/docs/sections/basic_usage/data_preparation.md#multi-turn-structured-reasoning
[glm-template]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/chat_template.jinja#L132-L156
[glm-guidance]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/README.md#L43-L46
