# First 10M training tokens: OpenPerfectBlend reserve

On December 2, 2026, the [local reserve][release] contains 6,000 distinct families for the first 10M fresh supervised training positions. It contains no new GLM responses. The 10M count starts when a worker commits a complete training response and reads back its feature file.

| Split | Families | Reviewed source turns | Packaging |
| --- | ---: | ---: | --- |
| Training | 4,800 | 5,891 | Ten disjoint shards of 480 families |
| Validation | 600 | 733 | Separate validation input |
| Sealed final test | 600 | 743 | Separate test input |

All eight OpenPerfectBlend sources and six original Parquet files are represented. All 7,367 turns point back to original user text. Of the selected families, 731 have a usable source follow-up; 215 end early at a held source turn. The hold does not erase an earlier usable turn.

## Selection rules

Use the [frozen family and exclusion tables][audit] at revision `af60f3c`. Choose one source path per family. Start from all eight sources and six physical files. Validation and final test keep their previous family assignments.

The first review wave included 8,100 distinct families. Their 3,752 source follow-ups received separate review. The opening reviews found only 511 other-STEM training candidates for 960 places. Many requests that mention science ask for an essay, a translation, or software. Two disjoint supplemental draws supplied 1,350 and 400 additional candidates without changing the task definition.

The task labels come from agents reading the actual request. Search terms only nominate candidates. A prompt can qualify if its main instruction is English, the answer is English or language-neutral code or math, and the necessary context is present. Stop a source path at its first unsuitable or unresolved turn; keep the preceding eligible turns. A surviving follow-up is still conditional on the target's preceding response.

Across the three draws, [primary reviewers][reviews] assessed all 9,850 openings and 5,178 follow-ups. Independent task reviews of 216 cases from the first two draws found six disagreements, which third reviewers resolved. The last 400 openings received a separate suitability review. These are agent assessments, not a human accuracy estimate. After the context-length and review checks, 2,953 eligible opening alternates remained outside the 6,000.

## What a worker receives

The user-only handoff contains the source text for each retained turn and the original source locator. Only the opening turn has precomputed prompt IDs. Those IDs are local predictions of the engine input; the generation worker must compare and record the actual IDs. Do not put review labels, historical assistant text, or scheduling metadata into GLM's prompt.

The [pinned tokenizer and template][target] ran locally on all 9,850 candidate openings. One exceeded 8,192 tokens, the maximum opening compatible with the measured 40,960-token engine context and a reserved 32,768 output tokens. A longer conversation can exceed this limit later; check it again before running each follow-up.

Only training families contribute to the 10M. Each training shard has 192 code, 144 math, 96 other-STEM, and 48 chat/instruction openers. Including every possible source-reviewed follow-up, the full training reserve has 2,423 code, 1,509 math, 1,279 other-STEM, and 680 chat turns. That is 41.1%, 25.6%, 21.7%, and 11.5%; exact opener proportions alone do not balance replies.

Use the [admission order][admission] for whole families, not whichever worker finishes first. It holds the first 200 fixed, then chooses among each shard's four domain queues using expected source-reviewed reply counts. At the first 3,000 families the 3,617 possible replies are 39.98% code, 30.02% math, 19.99% other STEM, and 10.01% chat. Those are input-side projections; measure the actual mix on complete retained training replies. Rejections and incompatible follow-ups cost time but contribute no unretained positions.

The 4,800 training families need to average about 2,083 usable training tokens each to supply 10M. Once the first 200 training families have actually been attempted, divide their retained training positions by all 200, including zero-yield families. About 417,000 usable positions at that point would be on pace, not proof of the final total. Keep separately any validation or test completions.

The [calibration index][calibration] identifies 100 families from shard 0 and 100 from shard 1, with 246 possible source turns. These families are already included in the 4,800. The [reserve state][state] records no production admission, accepted response, or training exposure. The [trainer qualification](arm-a-native-trainer-qualification.md) tracks the separate two-turn diagnostic and exact checkpoint tests before scaling.

The [reserve checks][checks] compared the selected turns to the frozen catalog and checked every offline opening-token digest. An independent draw reproduced all 9,850 ranked candidates. A [separate readback of the published batch][independent] reproduced all 6,000 opening token lists directly from the raw user messages, replayed the selection, and found no held-out or excluded family in training.

Stage only `data/train/shard-*.parquet` with the capture workers. Give the trainer their verified training feature files; never mount the offline reserve root or the held-out data in it. Project tests, types, and documentation checks passed. The pre-existing dead-code check still flags two unused values in `glm_flash_drafter/offline_eval.py:56-57`.

[audit]: openperfectblend-family-label-audit.md
[target]: ../../UPSTREAMS.toml#L3-L12
[release]: ../../artifacts/datasets/open-perfectblend/batch-001/release.json
[reviews]: ../../artifacts/datasets/open-perfectblend/batch-001/annotations/review_receipt.json
[admission]: ../../artifacts/datasets/open-perfectblend/batch-001/queues/admission/policy.json
[calibration]: ../../artifacts/datasets/open-perfectblend/batch-001/queues/calibration/first-200.parquet
[state]: ../../artifacts/datasets/open-perfectblend/batch-001/run-state.json
[checks]: ../../artifacts/datasets/open-perfectblend/batch-001/verification/production_checks.json
[independent]: ../../artifacts/datasets/open-perfectblend/batch-001-independent-readback.json
