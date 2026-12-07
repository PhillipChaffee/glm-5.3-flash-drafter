# OpenPerfectBlend historical inputs

All 96 measured serving inputs map to 89 source rows in the old 576-row pool. All 89 are already excluded. Of those 89 rows, 53 have a frozen training assignment, five have a validation assignment, and three have a final-test assignment. Serving exposure leaves those assignments intact. The serving workload was not an independent final test.

## Tables to import

| File | Record count | Grain |
| --- | ---: | --- |
| `history_rows.parquet` | 1,191 | One exclusion reason per source row. There are 802 distinct rows. |
| `history_splits.parquet` | 139 | One historical declaration per source row in this evidence. Keep the authority when joining families. |
| `serving_prompt_registry.parquet` | 151 | One original user message per measured request occurrence, including earlier turns. There are 138 distinct source addresses. |
| `serving_requests.parquet` | 96 | One input per measured slot. It contains the exact decoded input, including the template, prior replies, and long-input transformations. |
| `serving_exact_turn_matches.parquet` | 377 | One benchmark message, matching source turn, and text provenance per link. The links cover 364 source turns in 315 rows. |

`history_rows.parquet` includes all 576 pool rows and all 315 exact serving-text matches. The 802-row union includes 226 additional source rows beyond the 576. All 802 are among the existing 2,276 exclusions. Keep importing the full 2,276-row list.

The three requested schemas use DuckDB types:

```text
history_rows(source_row BIGINT, reason VARCHAR)
history_splits(source_row BIGINT, historical_split VARCHAR, authority VARCHAR,
               priority INTEGER, declaration_source VARCHAR, evidence_detail VARCHAR)
serving_prompt_registry(benchmark_id VARCHAR, prompt_text VARCHAR, serving_id VARCHAR,
                        source_row BIGINT, user_ordinal INTEGER, source_message_index INTEGER,
                        is_current_user BOOLEAN, text_provenance VARCHAR,
                        visible_user_text VARCHAR, source_text_sha256 VARCHAR)
```

`coverage.json` gives all seven table schemas, SHA-256 digests, cohorts, source-row IDs, counts, and limits. `input_sources.json` gives the input paths and hashes. `readback.json` records independent checks on the exported files. `SHA256SUMS` covers this handoff.

## Serving prompt identity

`evidence/serving_result.json` identifies the three `prompts_balanced/*.jsonl` files on `glm53-layer-stream-exp1-cache`. The three files at the root of this directory match its SHA-256 checksums. The local balanced files in `input_sources.json` also match the read-only volume copies byte for byte.

The pool builder stripped outer whitespace and rendered every message through the last nonempty user message. It kept the original assistant replies before that point. The historical ID ends in `:t0` even when the input contains multiple user turns. The pinned tokenizer and chat template reproduce all 576 pool arrays exactly. All 112 journal attempts also match their pool arrays.

Both short buckets have 32 exact pool inputs each. The long bucket has three unchanged inputs, three 4,096-token prefixes, and 26 repeated inputs cut to 4,096 tokens. The 29 changed entries keep the old `prompt_len` field. Use the actual array length. `serving_requests.parquet` contains 94 distinct arrays across 96 measured slots.

Use `benchmark_id, prompt_text` to match unchanged public source user messages. `prompt_text` retains original whitespace. `visible_user_text` records the first occurrence as it appeared in the measured input. Of 151 entries, 133 are identical, 15 differ by outer whitespace, and three are partial because the input ended. Each slot has one `is_current_user` entry. For the entire input, including repeated and partial turns, join `serving_requests.parquet` on `serving_id`.

The exact-text check searched all 1,884,616 catalog user turns. It checked the source string at every matching address. This check does not identify paraphrases or establish benchmark quality. External benchmark suites are outside this handoff.

## Split authority

| Priority | Authority | Rows | Evidence |
| ---: | --- | ---: | --- |
| 1 | `frozen_cache_sidecar` | 105 | Direct declarations in `evidence/samples_meta.jsonl`, also bound by the weighted-run preparation receipt. All 11 validation and 11 final-test declarations survive. |
| 2 | `frozen_stage1_rule_replay` | 2 | Source rows 880 and 1221 were accepted but absent from the surviving sidecar. The original seed and accepted population recover `train` for both. |
| 3 | `recorded_combined_pilot_plan` | 32 | All three submitted runs recorded the same 26 train, two validation, and four test declarations. The last run enqueued and cancelled 16. The other 16 remained in the plan. |

The original 107 accepted families retain 85 train, 11 validation, and 11 test assignments. An independent SQL calculation agreed with all 107. The 32 combined plan rows are disjoint from all 112 Stage 1 attempts. The combined run retained zero completions. Its qualification used `opb_107`, an earlier Stage 1 row.

The 576-row pool contains no split field. The combined driver ranked 464 unattempted candidates but wrote assignments for only 32. The other 432 and five Stage 1 cutoffs have no recorded split. `combined_candidate_context.parquet` records the driver’s candidate values for audit only. Do not use it to assign a training, validation, or test split.

The prior audit also ranked all 576 as a counterexample. It moves seven frozen validation rows into training and two frozen test rows into validation. It differs from the driver’s 464-row ranking on ten unselected rows. It agrees on all 32 recorded combined plan rows. `pilot_split_disagreements.parquet` preserves the 19 incompatible values and their source IDs. None is a replacement assignment. There are no contradictory recorded declarations on the same source row before wider family links. If linking different rows joins incompatible declarations, quarantine the family and retain each declaration.

## Reproduce

Run these commands from this directory. The local wrapper uses cached Python 3.13, DuckDB 2.0.1, tokenizers 0.23.1, Jinja2 3.1.6, and MarkupSafe 3.0.4. To use an existing environment elsewhere, set `HISTORY_PYTHON` to its Python executable. Pass `--repo` to the last two commands if the worktree moved. The catalog and pinned tokenizer must be available there.

```sh
sh history_python.sh history_inputs.py
sh history_python.sh build_history.py
sh history_python.sh verify_history.py --rebuild
shasum -a 256 -c SHA256SUMS
```

The scripts read cached evidence and the pinned catalog. They do not start a Modal job. The rebuild checks all seven Parquet files and `coverage.json` byte for byte. This session downloaded the three serving files read-only and later located byte-identical local copies.
