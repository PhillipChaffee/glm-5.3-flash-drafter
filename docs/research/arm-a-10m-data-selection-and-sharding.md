# Choosing the first 10M training tokens for raw Arm A

Recommendation, December 2, 2026: start with 6,000 eligible new OpenPerfectBlend prompt families. Capture about 10M fresh training-response tokens in ten mixed shards. Train one drafter on all ten.

A prompt family groups a conversation with known variants of the same problem. Count each position in a complete, retained training response once, including its reasoning and final emitted token. Prompts, earlier replies repeated as context, held-out replies, cutoffs, and later training passes add no fresh tokens.

## What Red Hat's result tells us

[Red Hat's checkpoint card][redhat] reports 1,731,254 regenerated rows, 1,723,733 valid examples, a 99/1 train/validation split, and three epochs. The 8,192-token limit applies to the whole sequence. The card gives no total for supervised response tokens.

The [Speculators recipe][redhat-regen] records one example per generation and masks the preceding conversation. One source conversation can therefore supply several examples. Red Hat mixed low, high, and max reasoning effort. Our max-effort, three-feature run answers a different question.

Red Hat reports 3.77 tokens per verification on average, including the verifier's token. Math reached 6.12, HumanEval 4.74, and QA 3.11. These are acceptance lengths, not speedups or evidence that 10M tokens can reproduce that checkpoint.

## Which families to select

Start with all six [pinned OpenPerfectBlend files][source-files]. I checked their published SHA-256 hashes and counted ordered messages on CPU with DuckDB 2.0.1. The source has eight source labels but no task-category column.

| Count on the pinned source | Result |
| --- | ---: |
| Conversation rows | 1,420,909 |
| Distinct exact inputs through the first user message, including any preceding messages | 888,588 |
| Conversations with multiple user turns | 215,296 |
| Rows sharing an opening input with one of the 576 pilot families | 2,276 |

The last row includes 1,700 matches outside the old list. I saved [all 2,276 row IDs][exclusions] for exclusion. Also compare candidates to the frozen evaluation prompts and any [public benchmarks][benchmarks] used for scoring. Review near matches because exact opening text misses paraphrases.

Use the [pilot mixture][mixture] as a starting choice for this 10M run. Apply it to retained training replies, then report the actual token shares. The prior approval covered the pilot; these weights are a recommendation for this run.

| Current user request | Target per 100 retained replies | Where to look in the blend | Pilot share of training tokens |
| --- | ---: | --- | ---: |
| Code | 40 | Evol-CodeAlpaca and coding requests in UltraInteract or chat sources | 66.8% |
| Math | 30 | MetaMathQA, Orca-Math, and mathematical requests in UltraInteract | 9.9% |
| Other science and engineering | 20 | Science explanations and engineering problems in mixed sources, including UltraChat and UltraFeedback | 18.5% |
| Chat and instructions | 10 | UltraChat, Arena, UltraFeedback, and AutoIF | 4.7% |

The last column uses the old pilot's labels. It shows why 40 coding replies per 100 does not mean 4M coding tokens. These weights assume a technical, English-first workload; we have no measured traffic mix.

1. Keep the original source revision, file, row, and ordered messages. Remove exact duplicate conversations. Group identical opening inputs and known problem variants before the split. Where available, recover identifiers such as MetaMath's `original_question` or UltraInteract's `parent_id`. Preserve frozen historical assignments and quarantine conflicting groups. See the [family rules][families], [MetaMath card][metamath], and [UltraInteract card][ultrainteract].
2. Assign each user turn one [task label from its request in context][eligibility]. Keep English-first requests with the required information. A Python implementation is code; a derivation is math; explaining a circuit is other engineering. A source name alone cannot decide. Review uncertain cases and spot-check labels from every source before bulk collection.
3. Rank eligible families across the full source with seed `42` and a stable hash of the family ID. Within each task, cover multiple sources and include opening and follow-up turns. Track rendered prompt lengths in three bands: up to 2,048, 2,049 to 8,192, and over 8,192 tokens. Give distinct families priority over extra versions of the same problem. Save the ranking and reserve list before generation.
4. Regenerate each selected conversation in order with the pinned target, `temperature=1`, `top_p=0.95`, max reasoning effort, and `clear_thinking=false`. Use each new reply as the history for the next turn. If a follow-up no longer makes sense or a response hits its length limit, keep earlier complete replies and stop that branch. [Generation policy][policy] · [completion rules][completion]

The historical pilot produced 313,154 training tokens from 112 attempted families, including 85 accepted training families. Its five cutoffs consumed 163,840 output tokens. At that yield, 10M corresponds to about 2,715 accepted training families, or 3,577 attempts across all splits if collected in the old proportions. [Pilot receipt][pilot] · [token count][native]

The sample was uneven: 409 of 576 pilot families came from the first 1,000 source rows. Resampling the 112 attempted families gives roughly 2,600 to 5,200 attempts for 10M at that pilot distribution. A 6,000-family candidate list leaves room for rejections. Update the forecast after the first 200 attempted families; sequential follow-ups and the new source mix can change yield.

## Split families first, then distribute work

Freeze both assignments in the manifest. The evaluation split decides what the drafter can see; the shard decides which worker owns a conversation.

| Assignment | Recommended split | What it controls |
| --- | --- | --- |
| Training, validation, final test | About 4,800 / 600 / 600 candidate families | Only training responses count toward 10M. Budget evaluation captures separately. |
| Capture work | Ten mixed shards, about 1M usable training tokens each | Each shard has its own families, reserves, and write directory. |
| GPU allocation | Two workers initially; ten total after qualification | Four H200s per worker. All ten use 40 of the available 50. |

Allocate the family split within task strata once. Save the assignment rather than rerunning the [rank-based splitter][splitter] on each shard or after failures. [Stage 1 historically split only accepted records][old-split]; rerunning it on the full old pool moves seven historical validation families into training.

Within each split, deal ranked families round-robin to shards within each task and prompt-length band. Keep a whole family on one shard. Reserve the next-ranked families in the same order. Balance retained reply counts as results arrive, but admit complete families in manifest order rather than favoring the fastest completions.

Stop each shard near 1M fresh training tokens at a whole-family boundary. Keep the final full reply and report the overshoot. Persist stable turn IDs, generation seeds, and per-attempt outcomes; after a restart admit each logical turn at most once. One controller merges verified shard manifests. [Modal Volume v2][volumes] supports concurrent writes to different files.

```mermaid
flowchart LR
    A["Group and rank eligible families"] --> B["Freeze family split"]
    B --> C["Training: ten mixed capture shards"]
    B --> D["Fixed validation families"]
    B --> E["Sealed final-test families"]
    C --> F["Shuffle one training index"]
    F --> G["One Arm A drafter"]
```

## Before going from two workers to ten

The [native capture check][native] matched all three layers at all 70 positions. It did not train on a persisted native record. The corrected completion collector has local tests; the timed pilot retained zero usable records.

- On the first two shards, retain a naturally stopped batch with short and long inputs and a coherent follow-up. Read it back from a second process. Exercise an interrupted collection and confirm there are no duplicate turns. Count those eligible training records toward the 10M.
- Adapt the [training reader][reader] and its [evaluation caller][eval] to the [native feature files][records]. For `P` prompt and `G` generated tokens, read `P+G` IDs and `P+G−1` feature rows. Row `P−1` predicts the first generated token. Column three is also the raw teacher state before the final RMSNorm. Verify a finite training update and the same next update after checkpoint reload.
- Check storage and context limits on this batch. Three width-4,096 BF16 vectors cost 24 KiB per stored position: at least 22.9 GiB per 1M training tokens, before extra prefix rows and holdouts. The pilot's 5 GiB storage cap is too small. Its [40,960-token context][engine] allows 8,192 prompt tokens when reserving all 32,768 output tokens. Qualify longer prefixes explicitly or report them as excluded. Preserve the full history.
- Measure usable training tokens per second through commit and independent readback. After scaling to ten workers, compare the per-worker rate and total cost per million with the two-worker result. The [existing cost table][native] still contains scenarios, not a production measurement.

Train from one shuffled index across all sealed shards with globally unique record IDs. Carry the task label explicitly: the [current evaluator][eval] reads the prefix of `opb_…` as a domain. Compare checkpoints at 1M, 5M, and 10M training exposures on the same validation families. Report per-task acceptance and matched serving tokens/s against target-only and native MTP; use a public drafter as a reference if it runs on the same stack. Use the sealed test only for the chosen checkpoint.

The source and pilot counts are in `artifacts/runs/glm53-arm-a-combined-capture/10m_sampling_audit.json`. The adjacent `audit_source_parquet.py.txt` and `audit_pilot_selection.py.txt` reproduce them. The full-source audit hashes ordered roles and text through the first user message; it does not claim to recover semantic families. No GPU job ran for this research.

[redhat]: https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark/blob/738c283a7e860d7dafce5785161466bc556e5cae/README.md
[redhat-regen]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/docs/user_guide/tutorials/response_regeneration.md
[source-files]: https://huggingface.co/datasets/mlabonne/open-perfectblend/tree/af60f3c18201652a83a93f46fcfee1b646ba3df7/data
[exclusions]: ../../artifacts/runs/glm53-arm-a-combined-capture/10m_pilot_opening_exclusions.jsonl
[benchmarks]: https://huggingface.co/datasets/RedHatAI/speculator_benchmarks/tree/2ae86affa2cb97a972b7fc681dd51c04fbff083e
[mixture]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6397222203
[families]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6397965477
[eligibility]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6397857074
[metamath]: https://huggingface.co/datasets/meta-math/MetaMathQA
[ultrainteract]: https://huggingface.co/datasets/openbmb/UltraInteract_sft
[policy]: layer-stream-selection-plan-inputs.md#approved-issue-4-controls-and-uncommitted-worktree-state
[completion]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/4#issuecomment-6398063289
[pilot]: layer-stream-selection-results.md#stage-0-and-stage-1-parity-regeneration-and-feature-cache
[native]: arm-a-combined-regen-capture-cost.md
[splitter]: ../../glm_flash_drafter/regeneration.py#L339-L373
[old-split]: ../../gpu/modal_workers/stage1_capture.py#L784-L788
[reader]: ../../gpu/modal_workers/stage3_train.py#L186-L216
[eval]: ../../gpu/modal_workers/stage3_train.py#L682-L700
[records]: ../../artifacts/runs/glm53-arm-a-combined-capture/corrected_collector_not_run.py.txt#L204-L230
[engine]: ../../artifacts/runs/glm53-arm-a-combined-capture/corrected_collector_not_run.py.txt#L239-L266
[volumes]: https://modal.com/docs/guide/volumes#in-v2-you-can-write-concurrently-from-hundreds-of-containers
