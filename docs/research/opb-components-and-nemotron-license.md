# OpenPerfectBlend components and Nemotron licensing

Evidence checked on 2026-10-24 for the [dataset decision][decision].
The user requested component statistics, a precise proposal, and clarification
of the Nemotron license-field concern. This review supplied evidence and a proposal.

The user later selected OpenPerfectBlend and English-first requests in the
[dataset review](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6396108007).
The Nemotron recipe below records the earlier proposal. The approved mixture
and conversation direction are in the
[conversation-policy review](openperfectblend-conversation-policy.md).

## Earlier recommendation

The review recommended a Nemotron v2 pilot for explicit category control,
subject to access review and sample inspection. OpenPerfectBlend offered simpler
access and direct GLM-family drafter precedent. The later user choice selects
that source for this research project.

The earlier preference for OpenPerfectBlend was about preparation effort, not
evidence of higher acceptance. Nemotron's published training permission is clear;
the remaining licensing uncertainty is prompt-level provenance and attribution,
especially for redistribution. A small license-column audit alone cannot settle
that issue. It should not be presented as an identified ban on training.

Neither source has demonstrated superiority at equal budget for our exact GLM
revision, max effort, temperature-zero generation, and approved drafter.

## OpenPerfectBlend: what is in it?

The author lists 1,509,010 input records before cleanup. The pinned blend contains
1,420,909 rows, a difference of 88,101, consistent with the reported removal of
about 88.1k duplicates. [Pinned blend card][opb]

The retained-source counts below come from the public viewer statistics for an
ungated mirror. During this check, both its Git HEAD and the statistics response's
`x-revision` matched `af60f3c18201652a83a93f46fcfee1b646ba3df7`; the response reported
`partial:false`. This verifies the statistics' reported snapshot, not an
independent count of every underlying record. [Mirror][mirror] · [Statistics][stats]

| Source | Main material | Author-listed input rows | Retained in blend | Share of blend | Retained / input |
| --- | --- | --- | --- | --- | --- |
| MetaMathQA | Augmented maths questions | 395,000 | 386,043 | 27.17% | 97.73% |
| UltraInteract | Maths, code and logic; reasoning paths | 288,579 | 272,266 | 19.16% | 94.35% |
| UltraChat | Synthetic multi-turn chat, writing and knowledge | 207,865 | 207,865 | 14.63% | 100.00% |
| Orca-Math | Maths word problems | 200,035 | 199,707 | 14.05% | 99.84% |
| UltraFeedback | Mixed instructions and answer-preference records | 187,405 | 125,255 | 8.82% | 66.84% |
| Evol-CodeAlpaca | Synthetic coding instructions | 111,272 | 111,272 | 7.83% | 100.00% |
| AutoIF | Instruction-following constraints | 61,492 | 61,492 | 4.33% | 100.00% |
| Arena-derived conversations | Human requests, model answers, human preferences | 57,362 | 57,009 | 4.01% | 99.38% |
| Total | Mixed | 1,509,010 | 1,420,909 | 100.00% | 94.16% |

Input means the contribution listed by the OpenPerfectBlend author, not always
the source repository's complete size or its number of independent questions.
Retained share and retention percentages were arithmetically checked.

### How the source pools differ from those counts

- MetaMath has 395,000 training records, but they include question rephrasings,
  backward questions, and answer augmentations around shared originals. Preserve
  those relationships where recoverable. [MetaMath card][metamath]
- UltraInteract has 288,579 instruction-response records from a family described
  as roughly 86k instructions. Several actions or tree paths can share an
  underlying instruction. Its `parent_id` does not survive in the blend schema.
  [UltraInteract card][ultrainteract]
- UltraChat contributes its 207,865-conversation `train_sft` pool. Other pools
  include 23,110 `test_sft`, 256,032 `train_gen`, and 28,304 `test_gen` records;
  those should not be added as automatically independent training coverage.
  [UltraChat card][ultrachat]
- Orca-Math has 200,035 training Q/A records, built from seed problems and
  synthetic expansion/answers. [Orca-Math card][orcamath]
- UltraFeedback has 61,135 training and 2,000 held-out base records exposed
  through overlapping views. Its 187,405 listed input rows match
  `3 * 61135 + 2000 + 1000 + 1000`. The construction script copies training
  records into preference and supervised views, then makes a generation view
  with the assistant removed. Neither 187,405 nor 125,255 means that many unique
  questions. [UltraFeedback card][ultrafeedback] · [Construction][feedback-code]
- Evol-CodeAlpaca's relevant training pool has 111,272 records. AutoIF's has
  61,492, with two message entries per record in the inspected statistics.
  [Evol card][evol] · [AutoIF card][autoif] · [AutoIF statistics][autoif-stats]
- The Arena conversion has 57,362 conversation rows; its current parent has
  57,477 battle records with two candidate answers and a human vote. Winner/tie
  conversion rules are not documented in the inspected export.
  [Conversion card][arena] · [Parent card][arena-parent]

The first five sources currently declare MIT; Evol, AutoIF, and the Arena
conversion declare Apache-2.0. Those are current repository declarations, not
proof of the blend's undocumented historical component revisions or every
underlying passage's rights.

### What the mixture means for a coding tilt

MetaMath plus Orca-Math make up 41.22% of retained rows. Dedicated Evol coding
records contribute 7.83%, but UltraInteract and other groups also contain code.
Therefore, neither "only 7.83% code" nor a precise total coding proportion follows
from this table.

A requested code/general/maths balance needs classification of usable inputs
and quota sampling. Dataset-source labels alone do not establish that balance.
Prompt shares also differ from generated-token and actual training-exposure shares.

## Nemotron: the licensing question

### What is now clear

NVIDIA's card expressly states:

> The data may be freely used to train and evaluate.

It declares the dataset predominantly CC-BY-4.0, with a small subset of WildChat
prompts under ODC-BY and Stack Overflow prompts under CC-BY-SA.
[Dataset card][nemotron]

No published NonCommercial or NoDerivatives restriction was found for this exact
release. Attribution and ShareAlike conditions are not blanket prohibitions on
training or commercial use. This is a finding about the published permissions,
not independent clearance of every record's provenance.

| Declared license | What it permits | Relevant conditions |
| --- | --- | --- |
| CC-BY 4.0 | Copying, adaptation and redistribution, including commercial use | Retain supplied attribution, notices and source/license links when sharing; identify changes |
| CC-BY-SA, version unspecified in NVIDIA's card | Use and adaptation under the applicable version | Attribution; shared adaptations have ShareAlike conditions; do not infer that every independent collection item or trained model automatically has the same license |
| ODC-BY, with WildChat pointing to 1.0 | Database use, extraction, modification and redistribution | Preserve applicable notices and database attribution; it does not itself license independent copyrights in every database item |

Primary license references: [CC-BY 4.0][cc-by], [CC-BY-SA 4.0][cc-by-sa], and
[ODC-BY 1.0][odc-by]. The ShareAlike 4.0 reference illustrates that version's
conditions; it does not establish the version applicable to each source prompt.

WildChat's own card points to ODC-BY 1.0. Stack Overflow's rules distinguish
CC-BY-SA 2.5, 3.0 and 4.0 by contribution date; source-post information is needed
to identify the applicable version. NVIDIA does not supply that mapping in the
reviewed public material. [WildChat license][wildchat-license] ·
[Stack Overflow licensing][stackoverflow-license]

### What remains unresolved

The current repository HEAD remains
`5c89e01dd720ae0f4058445ed49c5fb68a03c76e`, unchanged from our evidence pin.
The public report dated 2025-08-24 says its inspected license column was entirely
CC-BY-4.0, making the declared exceptions impossible to identify. On this review
date, the thread remains open with only the original comment and no maintainer
reply. Its all-row claim was not independently reproduced through gated data.
[Repository metadata][nemotron-meta] · [Discussion][license-discussion] ·
[Current discussion events][license-events]

A later open proposal corrects an 8B/9B typo, not licensing. No public correction
or authoritative "response license only" explanation was found. Some history
endpoints required authorized access, so this is not a complete older-history audit.
[Separate typo proposal][nemotron-typo]

The documented schema has a UUID and license field but no documented source-post
join. Public inventory contains no separate attribution registry or origin map.
Excluding one category cannot be assumed to remove every exception, particularly
when translated variants may exist.

The narrow missing information is a mapping from selected UUIDs to upstream
records, applicable license versions, and supplied attribution. A license-column
audit that only finds CC-BY values cannot prove the exceptions are absent.

### Practical consequence

The published permission supports considering Nemotron for the personal first
experiment. Private use does not require publishing private adaptations, but it
does not waive conditions on copies or transfers, including use of a hosted
generation service. Replacing the old answers does not remove obligations on
retained questions, translations, code, or context.

Do not label an exported regenerated corpus uniformly CC-BY-4.0 without resolving
the exceptions. Nor do these sources establish either automatic ShareAlike of
trained weights or automatic exemption. Publication requires its own decision
with the relevant provenance accounted for.

The practical missing-fact question for NVIDIA is:

> At revision `5c89e01...`, which UUIDs derive from WildChat or Stack Overflow,
> which source records/license versions/credits apply, and does `license`
> describe the prompt, response, or whole sample?

No message was sent to NVIDIA. This review clarifies the published permission
to train, but cannot fix the attribution map publicly.

### Access is a separate step

The repository is auto-gated and asks users to share Hugging Face information.
Public metadata requests Company and Institutional Email; the logged-out page
requires login to review the complete conditions. The user should inspect that
form and decide whether to request access. No conditions were accepted and no
gated rows were downloaded. [HF gate behavior][hf-gated]

## Earlier proposal for a Nemotron-first pilot

Everything below that was not already agreed is a proposal for review, not an
execution instruction or a researched optimum.

### Source and coverage

Pin `nvidia/Nemotron-Post-Training-Dataset-v2` at
`5c89e01dd720ae0f4058445ed49c5fb68a03c76e`. The named non-multilingual categories
contain 1,397,187 rows before eligibility checks:

| Category | Available rows | Proposed prompt share | Planned requests in a 50-prompt pilot |
| --- | --- | --- | --- |
| Code | 175,000 | 40% | 20 |
| Chat / instructions | 627,720 | 30% | 15 |
| Maths | 239,467 | 20% | 10 |
| STEM | 355,000 | 10% | 5 |

This combines 40% coding, 40% general/chat/STEM, and 20% maths. It is a pragmatic
starting allocation for broad coverage with a coding tilt, not a measured best
mixture. Actual token and supervision shares must be reported separately.
Category names and instructions still need row-level inspection; they do not
guarantee practical coding diversity or English text. [Distribution][nemotron]

Propose English-first natural-language requests while retaining varied programming
languages. Begin with self-contained opening requests, keeping their required
system instructions and supplied text/code. Do not copy old assistant answers
into these examples or detach dependent follow-ups from their history. Reject
missing images, attachments, or required tool/environment context for this first
text-only pilot. Multi-turn and tool-trajectory coverage remain separate choices.

### Reproducible selection and partitions

Record revision, actual config/split, shard/row locator, UUID, category, original
license field, and transformations. Verify the config name at access time: the
public example says `SFT`, while prior metadata reported `default`.

Deduplicate the complete input, preserving code-sensitive content. Group
recoverable parent/variant relationships. UUID alone does not prove independence.
Propose a fixed selection seed of 42 and an 80/10/10 train/validation/final-test
assignment by prompt family, recording the resulting manifest rather than
depending solely on a library's shuffle behavior.

Draw the measurement pilot only from training-designated families. This avoids
using prospective final-test examples to select filters, caps, or corpus weights.
Lost parent provenance remains a limitation to report, not something a hash repairs.

### Bounded generation proposal

Approved settings remain max effort and temperature zero, with Munito-first
qualification. The later [temperature clarification](training-data-temperature-and-size.md)
proposes temperature one for data generation while retaining zero for the
comparison/evaluation; that change is not yet approved. Proposed pilot limits are:

- Up to 50 distinct prompt requests, with the category allocation above.
- At most 4,096 rendered input tokens under the pinned tokenizer; exclude longer
  pilot inputs rather than silently truncating required context.
- At most 8,192 generated tokens per request, covering reasoning and answer.
- At most 250,000 generated tokens in aggregate. Reserve a request's maximum
  allowance before starting it; stop if the remaining budget cannot cover it.
- Keep every attempt and finish reason. Do not automatically extend limits or
  retry to obtain more complete samples; review cutoffs and domain-specific yield.

These are suggested cost/measurement limits, not final training sequence limits
or evidence that 50 prompts suffice for a generalizable drafter. The pilot may
end before all 50 requests or yield fewer complete examples. Provider accounting
and locally tokenized positions must be distinguished.

Keep complete raw requests, responses/streams, reasoning, final answers, settings,
headers/identifiers, usage and finish status. Preserve original token IDs if
available, and label local retokenization honestly. No full training corpus or
cache expansion should follow automatically from this pilot.

### Training-record and artifact direction

The proposed later unit is one assistant completion with its exact recorded
prefix. Prefix and earlier-history positions receive no loss; eligible current
reasoning/answer positions receive supervision under the approved next-token
alignment. Terminal-token reconstruction must be settled from the provider's
actual output contract, not fabricated from a generic `stop` status.

Feature capture, the six taps and separate raw teacher state M45, frozen components, and
the drafter architecture stay as already approved. The full training-data ceiling,
cache/compute budget, history policy, and provider-mismatch policy remain open.

Propose private first-run data/artifacts with a reproducible manifest and a
license/provenance ledger. Public redistribution is a separate choice; do not
claim the unresolved source exceptions have been cleared. This pilot proposal
does not start collection, authorize a paid service, or select a full training run.

## Evidence boundary

Two direct general researchers checked component accounting and current license
disclosures. The main session also read NVIDIA's card, the current discussion
events, and the pinned OpenPerfectBlend card. Totals and percentages were checked
arithmetically. No gated conditions were accepted, no gated corpus downloaded,
and no inference, feature capture, or training ran.

## Sources

[decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4
[opb]: https://huggingface.co/datasets/mlabonne/open-perfectblend/blob/af60f3c18201652a83a93f46fcfee1b646ba3df7/README.md
[mirror]: https://huggingface.co/api/datasets/dekangli/open-perfectblend
[stats]: https://datasets-server.huggingface.co/statistics?dataset=dekangli%2Fopen-perfectblend&config=default&split=train
[metamath]: https://huggingface.co/datasets/meta-math/MetaMathQA/blob/aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18/README.md
[ultrainteract]: https://huggingface.co/datasets/openbmb/UltraInteract_sft/blob/2b102e45f52d1f28b69db810e0d2f48db456272e/README.md
[ultrachat]: https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/blob/8049631c405ae6576f93f445c6b8166f76f5505a/README.md
[orcamath]: https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k/blob/29255d1770cc4eac66e5e7fa378cba542c026350/README.md
[ultrafeedback]: https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/blob/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85/README.md
[feedback-code]: https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/blob/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85/create_dataset.py
[evol]: https://huggingface.co/datasets/theblackcat102/evol-codealpaca-v1/blob/c75242318519b5470635e84064baed7c78594020/README.md
[autoif]: https://huggingface.co/datasets/Post-training-Data-Flywheel/AutoIF-instruct-61k/blob/0705aa867cce36d595123cb34f4a35281e6acc7c/README.md
[autoif-stats]: https://datasets-server.huggingface.co/statistics?dataset=Post-training-Data-Flywheel%2FAutoIF-instruct-61k&config=default&split=train
[arena]: https://huggingface.co/datasets/mlabonne/lmsys-arena-human-preference-55k-sharegpt/blob/a5c298838e4bd8a8c9165d80b725b92b9e2ef285/README.md
[arena-parent]: https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k/blob/18c298340948c0e7f7727399fd459cca6ce0ca6f/README.md
[nemotron]: https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2
[nemotron-meta]: https://huggingface.co/api/datasets/nvidia/Nemotron-Post-Training-Dataset-v2
[license-discussion]: https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2/discussions/2
[license-events]: https://huggingface.co/api/datasets/nvidia/Nemotron-Post-Training-Dataset-v2/discussions/2
[nemotron-typo]: https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2/discussions/3
[cc-by]: https://creativecommons.org/licenses/by/4.0/legalcode.en
[cc-by-sa]: https://creativecommons.org/licenses/by-sa/4.0/legalcode.en
[odc-by]: https://opendatacommons.org/licenses/by/1-0/
[wildchat-license]: https://huggingface.co/datasets/allenai/WildChat/blob/f66566ceaaeb619dd98ffb0f3bf3ce1f86775ac4/README.md
[stackoverflow-license]: https://stackoverflow.com/help/licensing
[hf-gated]: https://huggingface.co/docs/hub/datasets-gated
