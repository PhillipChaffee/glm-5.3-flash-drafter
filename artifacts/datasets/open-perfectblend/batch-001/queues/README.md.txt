# CPU queues for the first 10M OpenPerfectBlend reserve

`make_shards.py` takes a frozen list of 6,000 candidate families and publishes their queue indices. The reserve contains 4,800 training, 600 validation, and 600 final-test families. A rank gives a candidate a place in the reserve. It grants no data approval or dispatch authority.

## Build

Use Python 3.13 with DuckDB 2.0.1. The script needs only DuckDB and the standard library. From this directory, use the installed environment or the local `uv` cache:

```sh
uv run --offline --no-project --python 3.13 --with duckdb==2.0.1 \
  python -B make_shards.py selection.parquet turns.parquet opening_tokens.parquet new_dir
```

Give each input as one local file. Keep the files immutable during assembly. Create the parent directory of `new_dir` first. Give each run a new output name. The script stages its output beside that name and reads back every Parquet row before publishing the directory. An invalid input leaves no published directory. On success, the command prints the path to `receipt.json`.

### Input columns

| File | Required columns | Contract |
| --- | --- | --- |
| `selection.parquet` | `family_id VARCHAR`, `source VARCHAR`, `source_row BIGINT`, `split VARCHAR`, `opener_domain VARCHAR`, `selection_rank BIGINT` | One frozen representative per family. Both `family_id` and `source_row` are unique across all splits. Rank and row are nonnegative. |
| `turns.parquet` | `family_id VARCHAR`, `source_row BIGINT`, `user_ordinal INTEGER`, `domain VARCHAR` | Only the reviewed source prefix of each selected representative. Ordinals start at zero and have no gaps. The opener's domain matches the selection. A follow-up can have a different domain. |
| `opening_tokens.parquet` | `source_row BIGINT`, `opening_ids INTEGER[]`, `prompt_len BIGINT` | Exactly one entry per selected row. Additional source rows stay outside the queues. Each selected list contains `prompt_len` non-null IDs in `[0,154880)` and is nonempty. |

The script also accepts narrower integer columns for scalar addresses and lengths. If `turns` contains `split`, every turn must match its family's split. If `turns` contains `source_message_index`, the script carries the original zero-based message position. Known positions must allow the source turn order. A missing position stays null. Review IDs, text hashes, and other provenance stay in the source table. The script trusts the supplied selection, reviewed prefixes, and tokenizer provenance. It cannot detect an omitted bad turn or a wrong frozen split without the upstream ledgers.

## Output indices

| Path relative to `new_dir` | Rows or order |
| --- | --- |
| `all_assignments.parquet` | Offline packaging index. One row per family, sorted by `source_row`. The only columns are `family_id`, `source_row`, `split`, `logical_shard`, and `queue_order`. |
| `train/shard-00/families.parquet` through `train/shard-09/families.parquet` | 480 distinct whole families per shard. Read by `queue_order`. |
| `train/shard-00/turns.parquet` through `train/shard-09/turns.parquet` | Reviewed turn addresses of those families. Read by `queue_order, user_ordinal`. |
| `calibration/first-200.parquet` | Exact family index rows for `train_order` 0 through 199. These 200 also occur in training. |
| `heldout/validation/validation-{families,turns}.parquet` | One independent validation queue, with `queue_order` starting at zero. |
| `heldout/sealed-final-test/final-test-{families,turns}.parquet` | One independent final-test queue, with `queue_order` starting at zero. |
| `receipt.json` | Input and output SHA-256 digests, schema, recipe, queue composition, and calibration counts. Output names are relative paths. |

For training candidate lookups, use `train/shard-??/families.parquet` and `train/shard-??/turns.parquet`. Give the trainer only its train-only accepted capture manifest. Do not mount the reserve root, the input Parquet files, or either held-out directory in the trainer. Directory names isolate globs. They do not implement access controls. No output Parquet contains prompt text, historical replies, opening IDs, or generated outputs.

On the offline packaging host, join turn locators to `all_assignments.parquet` on `(family_id, source_row, split)`. Filter `split='train'` before writing a training shard. The packaging index uses shard numbers 0 through 9 for training and `-1` for both held-out splits. The split distinguishes validation from the final test. `queue_order` matches the family's position in its own index. A DuckDB example for shard 0:

```sql
SELECT a.family_id, a.source_row, a.queue_order, t.user_ordinal, t.domain
FROM read_parquet('new_dir/all_assignments.parquet') a
JOIN read_parquet('turns.parquet') t USING (family_id, source_row, split)
WHERE a.split = 'train' AND a.logical_shard = 0
ORDER BY a.queue_order, t.user_ordinal;
```

The family and turn indices carry `split`, `family_id`, `source_row`, `queue_order`, `logical_shard`, `train_order`, and `dispatch_authorized`. All orders start at zero. `queue_order` is local to a single queue. `train_order` fixes the order across all ten training queues. `logical_shard` and `train_order` are null in the independent held-out queues. `dispatch_authorized` is false on every family and turn row.

The family index also has `source`, `opener_domain`, `selection_rank`, `prompt_len`, `length_band`, `prefix_turns`, and `requires_long_context_qualification`. The three bands are `<=2048`, `2049..8192`, and `>8192`. The last band needs separate context qualification. The pilot's 40,960-token context reserves 32,768 tokens for output. Crossing the 8,192-token prompt limit never shortens, skips, or re-ranks a family.

The turn index adds `user_ordinal`, nullable `source_message_index`, current `domain`, `turn_id`, `generation_seed`, `requires_accepted_predecessor`, and nullable `requires_long_context_qualification`. Only the opener has a known prompt length when these indices are built. Its long-context flag matches its family. Every follow-up has a null flag and requires its accepted predecessor.

## Queue and calibration order

Each training shard has exactly 192 code, 144 math, 96 other STEM, and 48 chat openings. Each held-out queue has 240, 180, 120, and 60 openings in the same order of domains. Every ten openers repeat `code, math, stem, code, chat, math, code, stem, code, math`.

A cell groups one opener domain, length band, source, and single-turn or multi-turn status. Within each domain, the assembler sorts cells by band, source, and status. It sorts each cell by `(selection_rank, family_id)`. A continuous, repeating deal over shards 0 through 9 gives each cell at most one more family in any shard than in another. Unavailable sources or bands receive no invented quota.

Within a shard and domain, the assembler spreads each cell's ranked families over the queue in proportion to the cell's size. It spaces each cell evenly, with a fixed hash offset. The merge preserves rank order within the cell. The domain cycle then interleaves the four streams. Queue order can differ from raw candidate rank because sources and domains interleave. Neither physical input order, a worker ID, nor a model outcome participates.

The first two logical shards share calibration. Take ten families from shard 0, then ten from shard 1. Repeat ten times. This gives 100 per shard and an 80/60/40/20 opening mix overall. After those first 200, visit the remaining ten-family blocks by local depth and then shard number. These blocks preserve each shard's frozen order.

At collection time, record which of the first 200 families were actually attempted. Refresh the yield forecast from their measured attempts and retained replies. A held family is not an attempt. Report incomplete calibration or resolve its qualification before drawing conclusions. Do not fill a missing attempt with whichever worker finishes next.

## Turn identity, seeds, and retries

The immutable source address is `(source_revision, source_row, user_ordinal)`. The logical ID inside this reserve is `<family_id>:t<user_ordinal>` in base ten. Use the recipe and source revision from `receipt.json` with the logical ID when storing attempts. A different recipe belongs in a different run journal.

The seed key is a JSON array:

```text
["opb-turn-seed-v1", 42, source_revision, recipe_sha256, family_id, user_ordinal]
```

For both the recipe and seed key, use compact UTF-8 JSON with sorted object keys, `ensure_ascii=False`, and no trailing newline. Preserve the recipe's `temperature` value as `1.0`. SHA-256 of the recipe gives the lowercase hex `recipe_sha256`. SHA-256 of the seed key gives the seed bytes. Read the first eight bytes as an unsigned big-endian integer, then keep the low 63 bits. The assembler rejects a repeated turn ID or seed.

Reuse the same logical ID and seed on retries. Record the attempt number separately. Commit at most one accepted result per logical turn. A seed does not guarantee identical outputs across engines or hardware. Before a follow-up, commit the complete predecessor, rebuild the prompt from accepted GLM history, and check its context length and meaning. If the branch fails, keep the earlier accepted prefix. The turn index contains no follow-up token IDs or guessed prompt lengths.

## What the counts measure

`candidate_family_caps` and each shard's counts describe openers. `candidate_prefix_turns` counts possible requests before generation. `prefix_turns_by_domain` counts current requests, including eligible follow-ups. The proposed 40/30/20/10 target counts retained **training replies** by the current request's domain. Inspect the accepted capture manifest to measure that mix.

Only distinct response positions in complete retained training replies count toward the 10M fresh-position goal. Prompt tokens, failed attempts, retries, held-out replies, and repeated training exposures add no fresh positions. This CPU run measures neither retained replies nor token yield.

## Reproduce the synthetic checks

Use the same DuckDB environment:

```sh
python -B verify_synthetic.py new_synthetic_dir
```

The independent reader checks the stored indices against the synthetic inputs. The test also runs the CLI on shuffled files and malformed inputs. `new_synthetic_dir/verified_receipt.json` records the comparisons and rejection results. The `synthetic/` directory beside this document contains the verified run.

Contract sources at worktree revision `e352afe`: `docs/research/openperfectblend-generation-capture-prep.md`, `docs/research/arm-a-10m-data-selection-and-sharding.md`, `UPSTREAMS.toml`, `reference/SHA256SUMS`, and `glm_flash_drafter/regeneration.py`.
