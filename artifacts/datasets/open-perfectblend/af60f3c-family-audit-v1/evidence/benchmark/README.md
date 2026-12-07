# Pinned scoring-prompt leakage screen

Hold **983 OpenPerfectBlend source rows** before selecting training families. **37** contain a complete scoring prompt: 6 exact whole messages, 4 verbatim embedded copies and 27 case-sensitive layout-only embedded copies. The other **946** have partial or near matches; quarantine them for review. A row can match several prompts: the output has 1,013 turn/benchmark pairs. These are holds, not links between training families.

## Inputs and coverage

- [Pinned scoring files](https://huggingface.co/datasets/RedHatAI/speculator_benchmarks/tree/2ae86affa2cb97a972b7fc681dd51c04fbff083e): nine JSONLs, 924 input records, 841 distinct exact `prompt` texts. `question.jsonl` and `writing.jsonl` have identical bytes. Three additional duplicate records occur within `tool_call.jsonl`. `source/` retains the files; `registry_coverage.json` records Git blob IDs, byte sizes and SHA-256s. Historical reference answers, canonical solutions and tests do not enter the registry. Examples already embedded in the actual scoring input stay in that input.
- `catalog_inputs/` contains the structural receipt, its six raw source shards and both indexes, plus the other receipt payloads. Receipt SHA-256: `177b2fc7fcabd413d70063598610150336acd8b4943933c7889f212a394bf8ad`. Every raw human message was compared with its row/turn locator, original message index, text SHA-256, character length and UTF-8 byte length. All addresses agreed.
- Processed all **1,884,616** user messages: 1,420,909 openings and 463,707 follow-ups. This includes the full text of each individual message: 776,532,575 UTF-8 bytes in total and 16 blank messages. For the lexical comparison, identical literal strings are processed once (1,351,401 distinct strings). The scan checks for hash collisions before restoring every hold to every original address. No message was shortened. No later turn crossed a hold threshold in this catalog; the injected follow-up fixture checks that later matches and repeated texts survive the join.

## Files for selection

| File | Key and contents |
| --- | --- |
| `benchmark_hits.parquet` | `source_row BIGINT, reason VARCHAR, benchmark_id VARCHAR, disposition VARCHAR, user_ordinal SMALLINT, source_message_index SMALLINT, user_text_sha256 BLOB`, followed by match evidence. One best reason per **turn and benchmark**; one row can have several benchmark IDs. `disposition` is `exclude` or `quarantine`. |
| `benchmark_registry.parquet` | `benchmark_id VARCHAR, prompt_text VARCHAR, dataset_names VARCHAR[], source_locations JSON, alias_count INTEGER`. The registry groups original strings before minting `specbench:<sha256-of-original-UTF-8>`. Each location retains filename, 1-based JSONL line, upstream ID, category and optional original ID. |
| `parent_benchmark_hits.parquet` | `parent_key VARCHAR, reason VARCHAR, benchmark_id VARCHAR`. The supplied 90,952 recovered parent texts produced 31 quarantined parent keys (33 key/benchmark pairs) and no confirmed matches. `lineage_parent_texts.parquet` retains the exact inputs, SHA-256 `2815ec5745af264ee9b37e7c25ea3414869e965b21825e7e271d0bfa8585158c`. Parent keys and catalog row counts refer to different populations; do not add the counts. |
| `benchmark_coverage.json` | Counts by reason, corpus source, benchmark dataset and turn position. Counts by dataset include aliases and must not be summed. Includes an independent DuckDB join on **raw string equality** for exact matches. |
| `shingle_frequencies.json.gz` | Number of distinct benchmark IDs and distinct catalog text values containing each benchmark trigram. Reused when screening parent texts. |
| `control_parents.parquet`, `control_results.json`, `control_parent_hits.*` | Synthetic user inputs, expected and observed control dispositions, and public parent-command outputs. |
| `evidence_readback.json`, `SHA256SUMS` | Independent read-back of every saved hit's evidence and all 924 aliases; digests of sources, scripts, outputs and tests. |

Evidence includes the matched scoring-input view, zero-based half-open token offsets on both sides, token lengths and the applicable exact-span length, edit distance or distinct-shingle numerator/denominator. Scores for different views are not pooled. `rare_anchors` counts distinct nonoverlapping selective trigrams. Family selection must hold the confirmed family of an excluded row under its own lineage policy. An ambiguous benchmark match does not establish a family relationship.

## How the screen decides

1. **Keep whole inputs.** The registry includes the literal full RAG passages, tool schemas, instructions, code examples and user requests. For partial evidence, also index the RAG question, translation passage, article, HumanEval description (up to the first `>>>`), tool query, and individual lines of explicit multi-turn tool queries. Tool schemas have stricter thresholds. Eight tool format-sensitivity inputs contain only a subcategory and a reference ID; match their complete input, not the shared header.
2. **Find candidates without an all-pairs join.** For search, apply Unicode NFC, lowercase, skip whitespace and tokenize words, multi-character operators and every remaining non-whitespace character. No stemming, digit replacement, operator removal or prompt-length limit. For every complete view, index one compulsory contiguous trigram (the least frequent in the catalog). A complete token match necessarily contains that trigram. For near candidates, use trigrams found in at most 3 canonical scoring inputs and at most 256 distinct catalog texts. Require content beyond stop words and common task/JSON scaffold; short mathematical expressions may also use rare variable/number/operator triples. Frequencies came from all 1,351,401 distinct catalog texts, not a sample. Candidate lists and positions are not truncated.
3. **Confirm only the entire scoring input.** Exact raw equality always counts. For embedded verbatim copies, verify token boundaries, at least 9 tokens, and 3 distinct content words (or a short mathematical expression). The layout-only rule requires at least 12 tokens and 4 content words (or a short mathematical expression). It preserves case, numbers, operators and the existence of whitespace separators. For HumanEval, tool calls, coding, extraction and code-looking prompts, it changes only CRLF and outer newline characters; interior indentation is preserved. Other complete token matches, including changed code case or indentation, are quarantined.
4. **Quarantine partial and near evidence.** A verified complete component is partial evidence. A local near match must cover the entire benchmark view in a contiguous input window within `max(1, floor(0.18 × view_tokens))` token edits. For shorter partials, require a verified contiguous span of at least 16 tokens, or 10 tokens covering at least 80% of the shorter side; require at least two nonoverlapping rare anchors and content words. For patchier copies, require at least 50% of the shorter side's distinct trigrams in one aligned window, 9 shared trigrams, 5 shared content terms, and 4 ordered nonoverlapping rare anchors spanning at least half the shorter side. Short generic descriptions and boilerplate-only tool schemas do not suffice. `matcher.py` defines the additional per-view gates and the exact precedence of reasons.

## Run it

The only third-party dependency is DuckDB 2.0.1. These commands use the installed Python 3.13 environment. The ordinary rebuild runs offline; `--download` re-fetches the pinned public benchmark files.

```sh
B=/tmp/opencode-scratch/combined-regen-capture/selection-research-16278/family-audit/benchmark
PY=/Users/phillipchaffee/.cache/uv/archive-v0/oxDqDilhsr5W6hDpiEH8b/bin/python
export PYTHONDONTWRITEBYTECODE=1
"$PY" "$B/run_all.py" --prove-repeat
(cd "$B" && shasum -a 256 -c SHA256SUMS)
```

Apply the same screen to recovered parents:

```sh
"$PY" "$B/scan_parents.py" \
  /tmp/opencode-scratch/combined-regen-capture/selection-research-16278/family-audit/lineage/lineage_parent_texts.parquet \
  "$B/parent_benchmark_hits.parquet"
```

Input: `parent_key VARCHAR, parent_text VARCHAR`. Output: `parent_key VARCHAR, reason VARCHAR, benchmark_id VARCHAR`. Multiple text variants for one parent key are all screened; the main table keeps the strongest reason per `(parent_key, benchmark_id)`. The `.evidence.parquet` sidecar retains text-specific evidence; `.coverage.json` records the exact input digest and counts. The parent command needs the registry, its coverage JSON, the shingle-frequency file and its coverage JSON, plus the scripts. It does not need to revisit the raw corpus.

## What the controls establish

The 25 fixture cases include raw equality, a copy deep in a long wrapper, slight edits, changed numbers/operators, a RAG passage without its question, a tool query without its schema and unrelated boilerplate. The `$400`→`$410` and `<`→`>` variants each had token edit distance 1 and were quarantined. A RAG excerpt matched 110 tokens and was quarantined. A distributed-edit fixture shared 24 of 43 distinct trigrams and was quarantined. An unrelated tool schema, `hi there`, a generic translation instruction with different text, and a short common coding instruction produced no hold. All 841 canonical inputs self-matched. The token-edit implementation agreed with 3,720 independent dynamic-programming comparisons; test results also record exact offset checks and the follow-up/alias control.

**Limit:** This is a lexical screen, not a semantic recall estimate. It can miss paraphrases with different vocabulary, translations, changed identifier sets, very short generic fragments, or copies assembled across several separate user messages. The semantic paraphrase control deliberately yields no match. A shared context can be independently sourced. A hold is evidence for exclusion or review, not proof of provenance; absence of a hold does not certify that a family is clean.
