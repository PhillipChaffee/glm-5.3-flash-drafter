# GLM-5.3-Flash training disclosures and workload focus

Sources checked on 2026-10-24 for the [dataset decision][decision].
The exact target is `zai-org/GLM-5.3-Flash` at revision
`46a050bec13002ad29ee795c16e61cf4fa3c4a9c`.

## Answer

GLM-5.3-Flash is positioned as a broad-workload multimodal assistant with a
pronounced coding and agent-workflow focus. Public disclosures identify some
training work behind that emphasis. They do not establish that it is a maths
specialist or disclose the proportions of code, maths, and chat in its training.

This supports including realistic coding tasks in our prompt pool. It does not
supply an optimal drafter-data mixture or justify silently narrowing the approved
mixed text scope. The requests we intend to accelerate remain the main basis for
choosing coverage.

## What the publisher disclosed

| Topic | Flash-specific disclosure | What remains unknown |
| --- | --- | --- |
| Base and corpus scale | A newly trained base and a 30T-token multimodal pre-training corpus | Unique/deduplicated counts, actual exposure by stage, and a source inventory |
| Language/modality | English and Chinese card tags; explicitly multimodal corpus | Language proportions, programming-language distribution, text/image/video shares |
| Coding trajectories | Data synthesis for visual coding, environment interaction, inspecting outputs, and iterative refinement | Named datasets, seed sources, trajectory counts, and mixture weights |
| Reinforcement learning | Exploration of frontend coding with environment feedback; agent-based GUI verification | Final checkpoint's algorithms, reward definitions/weights, and which experiments entered the release |
| Maths and chat | Broad capability claims and evaluations | Flash-specific maths/chat dataset lists or sampling proportions |
| Long context | Long-context operation and evaluations up to a 1M-token context | Context-extension curriculum and training-length distribution |

Sources: [pinned model card][card] and [Flash launch article][launch].
The card's corpus-size statement is not a disclosed total of unique examples or
training exposure across all stages. Language tags are not a corpus breakdown.

The launch states:

> We developed data synthesis pipelines for visual coding, with a focus on visual self-evaluation and test-time improvement.

It also says:

> For frontend coding, we also explored reinforcement learning with environment feedback

The word "explored" matters. It documents work in that direction, not a complete
specification of the final checkpoint's reinforcement-learning recipe. In this
context, agentic coding means working in an environment, inspecting results, and
iterating using tools or feedback, rather than only answering isolated coding
questions.

The reviewed official material does not identify a named, reproducible training
dataset list or numeric code/maths/chat proportions for this Flash checkpoint.

## Keep the model identities separate

The pinned card and current card matched during the review; Hub history still
ended at the approved revision. [Model history][history]

The card links the GLM-5 technical report, which describes more detailed data and
training methods for GLM-5. It does not explicitly assign that full recipe to
GLM-5.3-Flash. Its Flash experiment concerns GLM-4.7-Flash, a different model.
[GLM-5 report][glm5-report]

The vendor repository distinguishes full GLM-5.3, which reuses GLM-5.2's base,
from GLM-5.3-Flash's newly trained base. The full model's launch and related
training papers must not be treated as Flash's undocumented recipe.
[Vendor repository][vendor]

Likewise, Red Hat's OpenPerfectBlend-based DSpark training describes the drafter,
not the GLM target's own training corpus. Max effort in an evaluation does not
disclose the reasoning-effort mixture used during training.

## Intended use and evaluation evidence

The Flash launch calls the model a default choice for a broad range of workloads.
Its official guide emphasizes visual coding, tool-driven work, documents, and
professional analysis. The disclosed coding emphasis is therefore broader than
competitive programming or short function-writing prompts.
[Launch article][launch] · [Model guide][guide]

The following results illustrate the evaluated tasks. They are not a common
scale for ranking coding against maths or chat, and they do not reveal training
mixture weights.

| Source | Evaluation | Published Flash result | Conditions and limits |
| --- | --- | --- | --- |
| Z.ai | Terminal-Bench 2.1 | 84.3 | Claude Code 2.1.207; temperature 1, top-p 1, six-hour timeout |
| Z.ai | DeepSWE v1.1 | 63.4 | mini-swe-agent; temperature 0.95, top-p 1, 400K context, six-hour timeout |
| Z.ai | Toolathlon Verified | 78.4 | Official service, pass@1 averaged over three runs; vendor report inspected |
| Z.ai | BabyVision | 53.4 | Temperature 1, top-p 0.95, 164K context and image-resizing conditions |
| Artificial Analysis | Intelligence Index v4.3.2 | 42 | Independent composite assessment; page metadata specifies max effort |
| LiveBench 2.0 | Coding / Long Agentic | 80.6 / 28.4 | Release 2026-10-14; max metadata, one run per suite; separate task scores |
| LiveBench 1.0 | AMPS_Hard / integrals_with_game | 97.0 / 45.0 | Archived 2026-06-25 question release; effort not disclosed with the row |

Sources: [official chart][vendor-chart], [launch notes][launch],
[Artificial Analysis model page][aa], [LiveBench 2.0 table][livebench2],
[LiveBench 2.0 protocol][livebench2-notes], [LiveBench metadata][livebench-metadata],
[LiveBench 1.0 table][livebench1], and [category definitions][livebench1-categories].

The pinned model card recommends max effort for benchmark reproduction, but
individual vendor footnotes do not consistently repeat effort settings. Most
listed vendor experiments use nonzero temperatures, unlike our temperature-zero
collection policy. External evaluations identify the Flash product name, not
an attestation to our exact Hugging Face weight revision.

Artificial Analysis's launch-era score of 57 used index v4.1.1; the live score
42 uses v4.3.2. That change alone is not evidence of model regression. Coding,
maths, agentic and visual benchmark scores also cannot be compared numerically
as though their difficulty and scoring were interchangeable.

No exact Flash entry was found in the checked MathArena model catalog. Direct
Arena conversational-preference results could not be verified because the page
returned an access error. The inspected evidence therefore does not establish
a comprehensive maths-versus-chat capability ranking.

## Implications for our dataset choice

1. Keep representative chat, code and quantitative-reasoning inputs under the
   currently approved scope. General instructions, writing, summarization, code
   explanation, debugging, editing, and mathematical reasoning are distinct
   workloads; a benchmark score does not determine their training weights.
2. Give practical coding coverage attention. A corpus of coding puzzles is not
   equivalent to the repository, terminal, debugging, and iterative editing
   workflows emphasized by the publisher.
3. Decide agent/tool coverage explicitly. Text-only can include serialized tool
   calls and responses, but coherent schemas, history, repository context, and
   feedback require their own data contract. This research does not approve that
   expansion or claim our current plaintext corpus covers multimodal workflows.
4. Choose proportions based on intended use and held-out drafter measurements.
   A coding-heavy intended deployment could justify more coding exposure; the
   disclosure does not itself select a majority-code mix or justify dropping maths
   and chat.

The drafter's objective is to approximate the target's predictions on the chosen
workload. A high target answer-quality score is not a measurement of how many
draft tokens will be accepted. [DSpark training objective][dspark-training]

The user selected OpenPerfectBlend and English-first requests in the
[dataset review](https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6396108007).
Its published drafter precedent supports that choice for this research project.
The inherited proportions do not reconstruct GLM's training corpus or establish
the best mixture for coding-agent use. The user approved 40% code, 30% maths,
20% other STEM, and 10% chat/instructions as the starting allocation.
The [dataset survey](open-dataset-selection.md) retains the earlier comparisons.

## Verification boundary

Two native general-agent research threads reviewed official training disclosures
and workload evaluations. Sources include the pinned/current card, vendor
repository, launch articles, linked papers, model guide, and selected independent
evaluation tables. Mutable sources were checked on 2026-10-24.

During the token-record research closeout, the original LiveBench metadata bundle
`main.27333af3.js` returned HTTP 404. The [LiveBench page][livebench-metadata]
loaded `main.58ddbc53.js`, whose `glm-5.3-flash` entry still specified `effort:"max"`.
The metadata citation now points to that page instead of a disposable build URL.

No model inference, training-data extraction, benchmark reproduction, or drafter
evaluation ran. Corpus composition and the final Flash training schedule remain
partly undisclosed. Our max/temperature-zero drafter behavior remains unmeasured.

## Sources

[decision]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4
[card]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/README.md
[history]: https://huggingface.co/api/models/zai-org/GLM-5.3-Flash/commits/main
[launch]: https://z.ai/blog/glm-5.3-flash
[guide]: https://docs.z.ai/guides/llm/glm-5.3-flash
[vendor]: https://github.com/zai-org/GLM-5/blob/83c03d317378f86f0a012f7c4cd48b6243c7e69b/README.md
[glm5-report]: https://arxiv.org/html/2602.15763v2
[vendor-chart]: https://raw.githubusercontent.com/zai-org/GLM-5/refs/heads/main/resources/bench_53.png
[aa]: https://artificialanalysis.ai/models/glm-5-3-flash
[livebench2]: https://livebench.ai/data/20261014/table.csv
[livebench2-notes]: https://livebench.ai/data/20261014/notes.json
[livebench-metadata]: https://livebench.ai/
[livebench1]: https://livebench.ai/v1/table_2026_06_25.csv
[livebench1-categories]: https://livebench.ai/v1/categories_2026_06_25.json
[dspark-training]: https://arxiv.org/html/2607.05147v1#S3.SS3
