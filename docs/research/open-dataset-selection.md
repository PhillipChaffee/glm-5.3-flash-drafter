# Open dataset selection for the first drafter experiment

Evidence reviewed on 2026-10-24 for the [dataset decision][decision].
The user selected OpenPerfectBlend and English-first requests in the later
[dataset review](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6396108007).
The [data-scaling review](drafter-data-scaling.md) examines how corpus size,
repeated training, and diversity affect acceptance and the budget.
The [target workload review](glm-training-and-workload-focus.md) documents
GLM-5.3-Flash's coding/agent emphasis and the limits of its training disclosures.

## Source decision

The initial survey favored a small, fixed, cleaned OpenPerfectBlend sample for
lower access/preparation effort. The later [component and license review](opb-components-and-nemotron-license.md)
clarifies that NVIDIA expressly permits training with Nemotron; unresolved
prompt-level attribution is not an identified training prohibition.

The subsequent Nemotron proposal favored explicit category control. The user
selected OpenPerfectBlend instead because of its published drafter precedent
and the project's research purpose. Neither source has demonstrated superiority
at equal budget for this exact GLM configuration.

The user approved 40% code, 30% maths, 20% other STEM, and 10% chat/instructions.
They also approved coherent native multi-turn conversations alongside single-turn
requests, with sequential fresh replies and current-response supervision. Earlier
reasoning retention and the mixture's counting unit remain open. The
[conversation-policy review](openperfectblend-conversation-policy.md) records the
source audit, published practice, and updated recommendation.

The approved experiment uses fresh, text-only GLM-5.3-Flash responses from
revision `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`, with max reasoning and
temperature zero. Existing dataset answers will be replaced; internal features
will be computed later through target replay. Munito-first, OrcaRouter-second
provider qualification is approved, but neither provider has been tested.
[Provider plan](hosted-provider-qualification.md)

## What are we deciding between?

The dataset supplies requests and their required context. We generate new GLM
reasoning and answers for those requests, then train the drafter to predict the
target along those sequences. We are not importing another model's answers as
the intended fresh-response corpus.

| Approach | What we control | Main tradeoff |
| --- | --- | --- |
| Sample a ready-made mix | Base corpus, exclusions, sampling and holdouts | Fastest route to an end-to-end experiment; inherits composition and provenance gaps |
| Build a chat/math/code blend | Explicit component choices and weights | More control, but more conversion, overlap checks, and sampling decisions |
| Choose a narrow domain | Concentrated exposure to one workload | Useful for narrow deployment; changes the currently approved mixed-domain scope |

Specialist drafters are real: Online Speculative Decoding studies math, code, SQL
and finance data. Its adaptation methods and objectives differ, so it does not
establish that narrowing our first experiment would be better. [OSD paper][osd]

The immediate choice is which inputs should represent the behavior our drafter
will accelerate. It is not which dataset contains the most impressive old
answers. Mixed chat/code/math also does not imply equal thirds; no weights have
been approved.

## The three practical base choices

Counts describe stored records, not certified unique prompts. License entries
report checked declarations, not an independent rights audit.

| Base | Size and unit | Schema and provenance | Access and declared licensing |
| --- | --- | --- | --- |
| OpenPerfectBlend | 1,420,909 stored conversation rows | `conversations` with `from`/`value`, plus `source`; eight-source blend; no native row/parent ID | Ungated; Apache-2.0 metadata; current components declare MIT/Apache-2.0; historical component revisions and conversion recipe missing |
| Nemotron Post-Training v2 | 6,341,414 rows overall; named chat/math/code splits total 1,042,187 | `messages`, UUID, category and generation metadata; includes reasoning variants | Auto-gated; CC-BY-4.0 metadata with declared ODC-BY/CC-BY-SA prompt exceptions |
| SmolTalk | 1,043,917 rows in `all/train`; 54,948 test rows | `messages` and source labels; broad, largely synthetic English mix with math/code and some tool-related material | Ungated; new Smol components Apache-2.0, inherited components retain their terms |

Pinned sources: [OpenPerfectBlend][opb], [Nemotron][nemotron], and
[SmolTalk][smoltalk].

### OpenPerfectBlend: the lowest-preparation proposal

OpenPerfectBlend offers a simple conversation schema and relevant published
drafter use, including the GLM-5.3-Flash family. Its source labels permit a
documented sample rather than an unexplained subset.

The following retained-source counts came from viewer statistics through an
ungated mirror with the same observed Git HEAD as the pinned source. The original
viewer returned errors. These are server-reported statistics, not an independent
Parquet recount. [Mirror identity][opb-sha] · [Viewer statistics][opb-stats]

| Source family | Retained rows | Main contribution |
| --- | --- | --- |
| MetaMathQA | 386,043 | Augmented mathematics questions |
| UltraInteract | 272,266 | Math, code and logical reasoning |
| UltraChat | 207,865 | Synthetic conversations |
| Orca-Math | 199,707 | Math word problems |
| UltraFeedback | 125,255 | Mixed instructions and preference-derived examples |
| Evol-CodeAlpaca | 111,272 | Synthetic coding instructions |
| AutoIF | 61,492 | Instruction-following constraints |
| Arena-derived conversations | 57,009 | Conversation and preference material |

MetaMath and Orca-Math together account for 41.22% of retained rows; Evol-CodeAlpaca
accounts for 7.83%. UltraInteract's 19.16% covers several domains, and
UltraFeedback is mixed too. These are source shares, not a measured domain
histogram. Published recipe classifications should not substitute for measuring
the current filtered sample.

The eight advertised component repositories currently declare MIT or Apache-2.0.
This confirms their current declarations, not historical input revisions or
every underlying passage's provenance. The blend does not preserve all component
metadata. [Component list][opb]

Missing old answers are not automatically defects for our purpose. One inspected
row contains a nonempty human request and no assistant response; it can still
supply a fresh-generation prompt after context checks. The important questions
are whether the request is complete, correctly ordered, and usable without
missing history. [Inspected row][opb-row]

### Nemotron: credible, with a prerequisite row audit

Nemotron offers clearer named categories and useful generation metadata.
Its four non-multilingual named splits contain:

- Chat: 627,720 rows.
- STEM: 355,000 rows.
- Math: 239,467 rows.
- Code: 175,000 rows.

These total 1,397,187, including chat. Five multilingual splits contain the other
4,944,227 rows. The split names do not establish every row's language.
Proportional sampling of only chat/math/code would produce approximately 60.23%
chat, 22.98% math and 16.79% code, rather than balanced thirds. [Pinned card][nemotron]

Authorized row inspection is still needed. A community report says the license
column does not identify the exceptions declared by the card; that report remains
unresolved and was not independently checked through gated rows. UUIDs also do
not establish unique underlying questions or recover all variant relationships.
[License-field discussion][license-issue]

The newer Chat-v3 release is not simply the next version of the broad mixture:
it focuses on chat/instruction following, includes simulated follow-ups, and
leaves some initial system/user content null for reconstruction from upstream
sources. [Newer chat release][nemotron-chat3]

### SmolTalk: a practical full-model-training alternative

SmolTalk has demonstrated use in SmolLM2 supervised fine-tuning, but the inspected
evidence does not establish comparable drafter-specific results. Its aggregate
`all` configuration must not be combined with component configurations as though
they were additional examples. [SmolTalk card][smoltalk]

SmolTalk2 is not automatically a simpler upgrade. Its SFT collection has 3,383,242
rows across 25 splits, with additional languages, reasoning variants, long
contexts, and context-bearing fields such as `custom_instructions` and `xml_tools`.
Its OpenThoughts component represents 86.74% of raw SFT tokens but has a published
sampling weight of `0.02`: uniform raw sampling would not reproduce the published
mixture. It was used for SmolLM3. [SmolTalk2 card][smoltalk2]

## What people actually trained with

Supervised fine-tuning teaches a language model using supplied answers.
Reinforcement learning optimizes behavior using rewards. Drafter training has a
different immediate goal: cheaply predicting continuations the target will accept.
Success for one purpose does not establish success for another.

| Training project | Dataset choice | What was actually done |
| --- | --- | --- |
| DeepSeek's Qwen/Gemma DSpark | OpenPerfectBlend | Target-regenerated responses; 1.3M reported samples, non-thinking recipe |
| Red Hat's GLM-5.3-Flash DSpark preview | OpenPerfectBlend | Fresh GLM responses; 1,723,733 prepared examples, mixed low/high/max effort |
| SpecForge EAGLE-3 releases | OpenPerfectBlend | Approximately 1.4M conversations, target regeneration, two epochs |
| Original EAGLE-3 | ShareGPT + UltraChat; OpenThoughts math addition for an R1-distilled target | General recipe regenerates responses; separate math weighting/response handling undisclosed |
| DFlash, Qwen3 family | Nemotron v2 + CodeAlpaca | Approximately 800k target-regenerated samples; component ratio undisclosed |
| NVIDIA MiniMax-M3 DSpark | Nemotron v2 | Two million target-regenerated text samples; original GPT replies excluded |
| Red Hat Qwen3-8B Thinking EAGLE-3 | Magpie-Pro + UltraChat | Training sources named; selected counts, weights and regeneration provenance unspecified |

Sources: [DeepSeek][deepspec], [GLM preview][glm-drafter],
[SpecForge][specforge-training], [EAGLE-3][eagle3], [DFlash][dflash],
[MiniMax drafter][minimax-drafter], and [Qwen thinking drafter][qwen-drafter].
These are actual training disclosures, not framework examples or evaluation sets.

EAGLE-3 reports 68k ShareGPT and 464k UltraChat "data entries." These should not
be equated with current conversation counts or SpecForge's 120k/200k input pools.
No paired selected-row manifest reconciles the definitions.

### What comparative results establish

SpecForge's introduction reports MATH-500 acceptance length rising from 2.82 to
3.48 when moving from 120k ShareGPT plus 200k UltraChat conversations to roughly
1.4M OpenPerfectBlend conversations. Source and volume change together; equal
compute, baseline regeneration, and other paired controls are not established.
The release context identifies Llama-3.1-8B/EAGLE-3, but the introductory sentence
does not provide a complete paired run manifest. [Paper comparison][specforge] ·
[Linked release][specforge-release]

The paper reports an additional 1.17× inference speedup. The linked card's plot
instead labels throughput 399.3 to 492.3 tokens/second, approximately 1.23×,
under its stated setup. Those figures should not be presented as one reproduced
measurement. SpecForge's acceptance-length implementation counts completion
tokens per verification step, including target-generated tokens.
[Acceptance metric][specforge-al]

TAPS supplies a smaller illustration of domain tradeoffs, with nominally
70k examples per arm for Llama-3-8B/EAGLE-2 at temperature zero:

| Published training set | MT-Bench acceptance length | MATH-500 acceptance length |
| --- | --- | --- |
| Math, 70k examples | 2.54 | 5.28 |
| Chat, 70k examples | 3.57 | 3.81 |
| Mixed, 35k + 35k examples | 3.37 | 4.44 |

This demonstrates a domain tradeoff within that setup. It retains source answers
and does not establish equal token budgets, GLM performance, or a prompt-only
regeneration advantage. [TAPS results][taps]

Likewise, SmolLM2 reports IFEval 46.67 after a SmolTalk epoch versus 27.26 after an
UltraChat epoch. That used the dataset answers to train a full model; it was not
a prompt-only, token-matched, or drafter experiment. [SmolLM2 Table 10][smollm-paper]

No inspected comparison isolates OpenPerfectBlend versus Nemotron under our
target, response policy, and budget.

## Specialist and alternative sources worth knowing

The following sources have different jobs. None is an automatic improvement to
the first mixed corpus.

| Source | Useful input and scale | Best reason to consider it | Preparation limit |
| --- | --- | --- | --- |
| UltraChat | 207,865 `train_sft` conversations with prompt IDs and messages | A simple synthetic chat component; used in Zephyr and drafters | Later turns can depend on original answers; no guaranteed code/math balance |
| Magicoder-OSS | 75,197 synthetic coding problems inspired by real source code | Everyday coding coverage; used in Magicoder full-model training | Seed language can differ from task language; inspect self-containment |
| MATH train | 7,500 training problems, with a separate 5,000-problem test set | Bounded subject/difficulty-controlled math component | Preserve diagram-code context and original heldouts |
| DeepMath-103K | 103,022 problem rows with three solutions and topic/difficulty fields | More advanced mathematics; used in math SFT/RL experiments | Model-estimated difficulty differs from MATH's scale; hard questions can be costly |
| OpenThoughts / OpenR1-Math | Reasoning collections with reusable questions and repeated or nested answers | Diverse reasoning problems; OpenThoughts math has EAGLE-3 precedent | Trace counts exaggerate independent prompt coverage; existing answer quality is not our supervision |
| CodeContests | 13,328 train, 117 validation and 165 test problems | Human competitive-programming tasks; AlphaCode precedent | More narrow and potentially expensive; retain complete statements and public examples |
| OpenCodeReasoning-2 | 2,572,641 samples; publisher claims 34,799 unique questions | Broader contest-question pool across APPS/TACO/CodeContests/Codeforces | `question` can be `-`; needs joins to source datasets and checked source revisions |
| ReasoningGym release | 15,000 procedural tasks across 104 environments | Logic, arithmetic, graph and game variety | RL-intended release; no demonstrated benefit for this drafter |
| OASST2 reviewed roots | 64,592 positively reviewed initial prompts in a separate export | Human-contributed requests without old assistant follow-ups | Multilingual selection; reviewed roots are not the same unit as messages or trees |
| WildChat filtered release | 3,199,860 conversations despite its 4.8M-family name | Natural human requests and topic changes | Missing browsing/image context, blank inputs and nonunique hashes need checks |

Sources: [UltraChat][ultrachat], [Magicoder][magicoder], [MATH][math],
[DeepMath][deepmath], [OpenThoughts][openthoughts], [OpenR1][openr1],
[CodeContests][codecontests], [OpenCodeReasoning][ocr2],
[ReasoningGym][reasoninggym], [OASST2][oasst], and [WildChat][wildchat].

### A minimal manual blend

If explicit component control becomes important, a plausible small combination
is UltraChat for chat, Magicoder-OSS for coding, and MATH training problems for
math. Their declared licenses are MIT, and each exposes usable prompt material.
The weights and sample size would still be our choices, not published optima.

Magicoder's generation instructions request self-contained problems. Reuse
`problem`, rather than automatically attaching its seed code; `lang` describes
the seed, not necessarily the requested task. MATH geometry context, including
`[asy]` material, must remain intact or the item must be excluded as unsuitable.
[Magicoder generation prompt][magicoder-prompt]

### Other broad collections and provenance qualifications

Tulu 3 and Dolci are genuine full-model training mixtures with useful source
annotations. Tulu has 939,343 stored rows and Dolci 2,152,112. Component-specific
terms, tool context and overlapping source families add preparation work; their
use for Tulu 3 and Olmo 3 does not establish stronger drafter evidence.
[Tulu][tulu] · [Dolci][dolci]

Magpie-Pro has actual Red Hat drafter precedent, but the relevant Llama-3
source-output restrictions need clarification for this intended use. Published
training use is not permission clearance. Both inspected filtered Magpie families
select long existing answers after other filters; that does not establish that
their questions are best for fresh GLM generation. [Magpie][magpie] ·
[Qwen-based variant][magpie-qwen] · [Source license][llama-license]

CodeFeedback's filtered query pool is easier to reuse than its conversations,
which mix independent packed questions, simulated follow-ups and execution
feedback. The releases declare Apache-2.0, but a synthetic Python component
labelled ShareGPT declares CC-BY-NC-ND-4.0. That inherited-terms conflict remains
unresolved. It should not be described as entirely human ShareGPT material or
as an uncomplicated permissive addition. [Filtered queries][codefeedback] ·
[Conversations][codefeedback-turns] · [Component provenance][codefeedback-source]

LMSYS-Chat-1M supplies real conversation data, but is gated, has custom
redistribution restrictions, and explicitly has not been benchmark-decontaminated.
Historical ShareGPT mirrors can split long conversations into chunks that lose
earlier context. OpenHermes 2.5 has broad model-training precedent but incomplete
source/license metadata in the inspected release. These remain alternatives,
not the lowest-preparation starting points. [LMSYS][lmsys] ·
[ShareGPT mirror][sharegpt] · [OpenHermes][openhermes]

## Why large reasoning datasets can waste generation budget

Large collections often count responses, not independent questions:

- OpenThoughts3 contains 1.2M traces, generated at 16 answers per question:
  roughly 75,000 sampled question instances, not a certified unique-prompt count.
  Its code questions were not fully deduplicated. [OpenThoughts3 paper][openthoughts-paper]
- OpenCodeReasoning-2 contains more than 2.5M samples but claims fewer than 35k
  unique questions. Reconstructing the questions requires extra work. [Card][ocr2]
- OpenR1's `default` and `extended` configurations contain 93,733 and 131,396
  problem rows; `all` is their 225,129-row union. Several answers are nested
  within a problem row. These configurations are not independent prompt pools.
  [OpenR1 card][openr1]

For supervised or reinforcement learning, verified solutions and multiple traces
can be the valuable product. Here, those answers will be discarded. Filtering
answers may still help identify clear, solvable questions, but it does not measure
their usefulness for our target's drafter.

Waste arises when repeated questions trigger repeated fresh generations, when
reconstruction yields little new coverage, or when selecting long/hard responses
indirectly makes our first prompt pool expensive. Temperature zero does not
provide intentional answer-sampling diversity; repeated identical inputs should
not be counted as broader prompt coverage.

Historical answer lengths do not forecast GLM max costs. Neither a million-row
release nor its published full-scale training run sets the minimum size for our
first end-to-end experiment.

## Opening prompts versus checked multi-turn conversations

The approved direction includes coherent native multi-turn conversations alongside
useful single-turn requests. The
[focused review](openperfectblend-conversation-policy.md) supersedes the earlier
opening-request-only recommendation.

In UltraChat, a later user request can refer to Ava from the original assistant's
story. A newly generated first answer may contain no Ava. Blindly replaying the
old follow-up creates a broken conversation. [Card example][ultrachat]

For fresh multi-turn training, preceding answers must be regenerated and later
requests checked against the new context. Keeping original assistant turns as
input would require an explicit mixed-provenance history policy.

Even the first outer user message may not be independent. UltraInteract examples
can embed old reasoning or tool observations inside the instruction itself, and
OpenPerfectBlend drops original parent IDs. System instructions also need care:
the blend's history does not establish preservation of every source system field,
while SmolTalk2 explicitly stores some context outside ordinary message text.
[UltraInteract][ultrainteract] · [AutoIF source schema][autoif] · [SmolTalk2][smoltalk2]

The audit should distinguish usable user-only requests from missing-context
requests, retain required instructions, and exclude tasks requiring unavailable
images, attachments or tool execution. An old assistant answer is not required
for a row to be useful to our generator.

## Overlap and held-out splits

OpenPerfectBlend already includes UltraChat, MetaMath and Evol-derived coding
material. Adding those families changes their weight without necessarily adding
independent coverage. CodeFeedback inherits Magicoder/Evol material; OpenThoughts2
includes OpenThoughts-114k and OpenR1; multiple reasoning collections reuse contest
questions. Shared lineage is documented, but duplicate percentages are unmeasured.
[Blend sources][opb] · [OpenThoughts2][openthoughts2]

Retain dataset revision, shard, row, selected turn, the complete-input hash,
available source/parent/conversation/tree IDs, and the extraction policy.
Deduplicate inputs and group related variants before assigning partitions.
Conversation branches, rewritten questions, translations and reasoning variants
should not leak across training and held-out evaluation. Lost parent IDs remain
a limitation; a text hash alone cannot prove independent origins.

A split called `train` does not guarantee benchmark separation.
Code-Contests-Plus repackages problems from the original training, validation and
test pools. Its new label does not preserve the old heldouts. Keep chosen
evaluation problems and related variants out of every training component.
[Code-Contests-Plus][codecontests-plus]

No corpus-wide overlap or contamination audit was completed here.

The user selected exact duplicate removal, known prompt-family grouping, and
approximately 80/10/10 of prompt families for training, validation, and final test.
Compare complete ordered source conversations without source labels or record IDs.
Preserve message text and roles, and retain the provenance of duplicate copies.
Different follow-ups remain distinct conversations.

Use seed 42 with the pinned source and stable ordering, then save the selected
identities and split assignments. Reuse that manifest across comparisons.
Report response, token, and category shares separately because family sizes vary.
Keep the final test out of configuration and checkpoint selection. This approval
does not establish that all unknown family relationships can be recovered.

## Decisions after this research

The source, English-first direction, task shares, and mixed conversation shape
are selected. Before generation, settle the quota unit, reasoning history,
held-out grouping, limits, and collection budget. After provider qualification
and a small cost measurement, select the
full sample size and source quotas. Specialist additions need demonstrated
coverage gaps rather than a larger headline dataset count.

The first experiment should establish that prompt preparation, fresh generation,
target replay, drafter training, checkpoint reload and evaluation work together
reproducibly within budget. It does not require a new mega-mixture or a claim of
state-of-the-art performance.

## Search and verification boundary

Three collectors scoped the search, four researcher tasks checked the shortlist,
and one isolated synthesis task combined their reports. The mixed-source collector
made 20 successful Hugging Face catalog queries and read 20 dataset cards. The
specialist collector made 22 queries and read 28 cards. The recipe collector
inspected 14 versioned papers plus trainer sources and model cards. These counts
overlap; they are not a count of unique datasets across the whole review.

Previews included 21 OpenPerfectBlend mirror rows, 10 other mixed-source rows,
and selected specialist examples. Nemotron gated rows were not accessed. Counts
are card/metadata observations rather than an independent full-corpus recount.
Card/code links pin revisions; viewer/discussion links are mutable observations.

No model inference, feature capture, training, GPU measurement, bulk quality
audit, or corpus-wide contamination audit ran. Published performance measurements
were not reproduced, and GLM generation costs remain unmeasured.

## Sources

[decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4
[opb]: https://huggingface.co/datasets/mlabonne/open-perfectblend/blob/af60f3c18201652a83a93f46fcfee1b646ba3df7/README.md
[opb-sha]: https://huggingface.co/api/datasets/dekangli/open-perfectblend?expand=sha
[opb-stats]: https://datasets-server.huggingface.co/statistics?dataset=dekangli%2Fopen-perfectblend&config=default&split=train
[opb-row]: https://datasets-server.huggingface.co/rows?dataset=dekangli%2Fopen-perfectblend&config=default&split=train&offset=29&length=1
[nemotron]: https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2/blob/5c89e01dd720ae0f4058445ed49c5fb68a03c76e/README.md
[license-issue]: https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2/discussions/2
[nemotron-chat3]: https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v3/blob/be3b3e04ef605ac9d3f8f35b9d5a632f4a3a3402/README.md
[smoltalk]: https://huggingface.co/datasets/HuggingFaceTB/smoltalk/blob/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa/README.md
[smoltalk2]: https://huggingface.co/datasets/HuggingFaceTB/smoltalk2/blob/fc6cc2103c066455aade5d7fbb346039ae36ca5e/README.md
[smollm-paper]: https://arxiv.org/html/2502.02737v1
[osd]: https://arxiv.org/html/2310.07177v4#S5
[deepspec]: https://arxiv.org/html/2607.05147v1#S4.SS1
[specforge]: https://arxiv.org/html/2603.18567v1#S1
[specforge-training]: https://arxiv.org/html/2603.18567v1#S6
[specforge-release]: https://huggingface.co/lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge/blob/4a8e38f7dbee5d6dc82369f59a58540855fe09af/README.md
[specforge-al]: https://github.com/sgl-project/SpecForge/blob/d2b4622c4a9ee2315ae6023323adf733e43f6f69/benchmarks/benchmarker/utils.py#L43-L76
[glm-drafter]: https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark-preview/blob/1972f1f0ebb5c1219e0a1f3344d642c857f5dfb4/README.md#training-details
[dflash]: https://arxiv.org/html/2602.06036v1#S5
[minimax-drafter]: https://huggingface.co/nvidia/MiniMax-M3-DSpark/blob/e82db0e1895bc4e0c339ce670b2b553899a57f59/README.md#training-dataset
[eagle3]: https://arxiv.org/html/2503.01840v2#S4
[taps]: https://arxiv.org/html/2603.27027v1#Sx4.T1
[ultrachat]: https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/blob/8049631c405ae6576f93f445c6b8166f76f5505a/README.md
[magicoder]: https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K/blob/5f839b1f368a76b161028bb9edff055db34022b2/README.md
[magicoder-prompt]: https://github.com/ise-uiuc/magicoder/blob/3ef43f0feaa2a48c3bb86d0b1f0d4482912d2e18/data/prompt.txt
[math]: https://huggingface.co/datasets/EleutherAI/hendrycks_math/blob/21a5633873b6a120296cce3e2df9d5550074f4a3/README.md
[deepmath]: https://huggingface.co/datasets/zwhe99/DeepMath-103K/blob/5cf055d1fe3d7a2eb19719ac020211469736ae44/README.md
[openthoughts]: https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k/blob/bd093c3994fd54d2390985b66988ddf282a55eb6/README.md
[openthoughts2]: https://huggingface.co/datasets/open-thoughts/OpenThoughts2-1M/blob/94d0ccf8474ad34e4ab5b235403755ff12e62826/README.md
[openthoughts-paper]: https://arxiv.org/html/2506.04178v1
[openr1]: https://huggingface.co/datasets/open-r1/OpenR1-Math-220k/blob/e4e141ec9dea9f8326f4d347be56105859b2bd68/README.md
[codecontests]: https://huggingface.co/datasets/deepmind/code_contests/blob/802411c3010cb00d1b05bad57ca77365a3c699d6/README.md
[codecontests-plus]: https://huggingface.co/datasets/ByteDance-Seed/Code-Contests-Plus/blob/96c850540fade31d384a25766461e0da6b08f5fc/README.md
[ocr2]: https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2/blob/eadf535931451525f3e5621d0f960c240bc62fd9/README.md
[reasoninggym]: https://huggingface.co/datasets/nvidia/Nemotron-RL-ReasoningGym-v1/blob/4c25c3b67c94c2201339232139b0315a03ac84f7/README.md
[ultrainteract]: https://huggingface.co/datasets/openbmb/UltraInteract_sft/blob/2b102e45f52d1f28b69db810e0d2f48db456272e/README.md
[autoif]: https://huggingface.co/datasets/Post-training-Data-Flywheel/AutoIF-instruct-61k/blob/0705aa867cce36d595123cb34f4a35281e6acc7c/README.md
[oasst]: https://huggingface.co/datasets/OpenAssistant/oasst2/blob/179dd21fc55192153d94adb0e0ce8f69e222bf75/README.md
[wildchat]: https://huggingface.co/datasets/allenai/WildChat-4.8M/blob/c827c6df8fcf008219ffaffa4d1dd77491099367/README.md
[tulu]: https://huggingface.co/datasets/allenai/tulu-3-sft-mixture/blob/b14afda60f1bbebe55d5d2fa1e4df5042f97f8be/README.md
[dolci]: https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT/blob/bd3c8f3a9b2cc5a9682e44b96ddd0bb2ff027221/README.md
[magpie]: https://huggingface.co/datasets/Magpie-Align/Magpie-Pro-300K-Filtered/blob/523df96eb7474e97bca6f378b3baa372a4735fcc/README.md
[magpie-qwen]: https://huggingface.co/datasets/Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered/blob/405a631281cfa086f4e49fe1b98cfadd9e44768d/README.md
[qwen-drafter]: https://huggingface.co/RedHatAI/Qwen3-8B-Thinking-speculator.eagle3/blob/7073be9cfb319c1cbf84d3f4c7592ee9fcdc31a5/README.md#model-overview
[llama-license]: https://huggingface.co/meta-llama/Meta-Llama-3-70B-Instruct/blob/50fd307e57011801c7833c87efa1984ddf2db42f/LICENSE
[codefeedback]: https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction/blob/a08c213a9748c66c15d0225814be80a2e77adf4a/README.md
[codefeedback-turns]: https://huggingface.co/datasets/m-a-p/Code-Feedback/blob/f411b16a97c910ac9acf8b0d0948e340aa77cc34/README.md
[codefeedback-source]: https://huggingface.co/datasets/ajibawa-2023/Python-Code-23k-ShareGPT/blob/3cd90afe6017be6f5ec3648ecd25620177446200/README.md
[lmsys]: https://huggingface.co/datasets/lmsys/lmsys-chat-1m/blob/200748d9d3cddcc9d782887541057aca0b18c5da/README.md
[sharegpt]: https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/192ab2185289094fc556ec8ce5ce1e8e587154ca/README.md
[openhermes]: https://huggingface.co/datasets/teknium/OpenHermes-2.5/blob/b82037821055c377bed0d495e72e46de3bc72e84/README.md
