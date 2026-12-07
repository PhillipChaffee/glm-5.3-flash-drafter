# OpenPerfectBlend family and label audit

December 2, 2026. The [family ledger][family-ledger] covers all 1,420,909 OpenPerfectBlend rows. Of 715,473 families, 699,753 passed the recorded overlap and structural screens. The 15,720 withheld families remain in the catalog with their reasons.

| Split | Families that passed the screens |
| --- | ---: |
| Training | 560,071 |
| Validation | 69,773 |
| Sealed final test | 69,909 |

These are candidates for review, not counts of usable replies or training tokens. No generation batch was selected and no GPU ran.

## Scope of the screens

The [structural catalog][structure] contains 1,420,909 source rows and 1,884,616 user turns. Each row retains its source address and each turn its message number. Aliases keep their provenance; the raw prompts are unchanged.

Use a verified parent identity to merge families. Hold ambiguous evidence separately: a similar formula or code template is a reason to inspect two prompts, not proof of a shared problem. Propagate confirmed evaluation matches and unresolved holds across the whole family, keeping the reason and the source row.

For a family with one recorded split, preserve it. With conflicting assignments, record every claim and give the family no usable split. New families use the [seed-42 split rule][split]; never re-rank the old rows when the candidate pool grows. Passing an overlap screen does not establish language or task eligibility.

Every one of the 658,309 MetaMath and UltraInteract rows matched exactly one upstream parent by its original question and answer. Sixteen rows stayed on hold because of blank requests or invalid parent text. The join also recovered 13,329 distinct math problems shared across the two sources after removing only their documented instruction headers. The remaining six OpenPerfectBlend sources do not have equivalent verified parent coverage.

The audit recovered all three historical serving files. Their 96 rendered inputs mapped to 89 source rows; 315 rows matched their user text exactly. All were already in the 2,276-row pilot exclusion list. The 107 historical cache assignments and 32 subsequent pilot declarations remain separate evidence. A prompt used to measure serving stays out of new training regardless of its old split.

The [public scoring registry][public-benchmark] contains 924 records and 841 distinct prompts across nine files. Screening all user turns found 37 source rows containing a complete scoring prompt and 946 rows with possible partial copies. The latter stay out pending review. The same screen covered 109,630 verified parent or problem-body keys; 31 had possible matches. Row and family counts overlap and must not be added.

An independent check found an identical 361-character problem used as both an opening and a follow-up across splits. Comparing every user turn of at least 40 characters across families found 209 repeated texts. The ledger holds all 462 affected families. Short generic follow-ups do not establish family identity. Rechecking the released candidate pool found zero exact cross-family repeats at that cutoff and no known excluded family in any usable split.

| Whole-corpus check | Observed before family reconciliation |
| --- | ---: |
| Exact openings in 2,527 spelling-only clusters | 5,137 |
| Distinct near-copy pairs with at least 92% five-word shingle similarity | 10,312 |
| User turns with literal GLM role or sequence delimiters | 10, from 9 source rows |
| Blank user turns | 16 |

The opening comparison used rare 12-word anchors in 723,925 sufficiently long opening prompts. It tested 582,317 candidate pairs. In a deterministic sample of 300 high-similarity pairs, 45 contained different numeric literals. That is why this screen does not automatically merge them. Short paraphrases, changed templates and common boilerplate can escape it. Delimiter matches trigger review; rewriting them silently would change the source input.

## Task hints

The content rules return a task only when one group of cues matches. They inspect the first 2,000 and last 500 characters of long prompts and omit source names.

| Hint | Corpus turns |
| --- | ---: |
| Code | 204,865 |
| Math | 446,243 |
| Other science and engineering | 21,608 |
| Chat and instructions | 56,477 |
| Unknown or conflicting cues | 1,155,423 |

These are search cues, not reviewed task or eligibility counts. A user turn can contain mathematical notation while asking for a program, or an English wrapper while asking for Italian output. Examine the requested work and the output language before selecting it.

## Independent review of 400 turns

The audit selected 50 distinct training families per source with seed 42: 368 opening turns and 32 follow-ups. Each turn received two independent, blinded agent readings. Both reviewers agreed on all five fields for 394 of the 400 cases. A third agent resolved six disagreements. These are agent assessments, not human-validated ground truth.

| Result on the reviewed turn | Count | What it means for selection |
| --- | ---: | --- |
| Eligible on the source history | 375 | 102 code, 132 math, 23 other STEM, and 118 chat/instructions. A follow-up still needs a compatibility check after GLM answers. |
| Excluded | 20 | Ten require an external action or current source, eight omit needed context, and two require a non-English answer. |
| Unresolved | 5 | Keep them out until someone resolves the requested language or task. |

The content rules emitted a task for 142 audit cases and matched the reviewed domain in 124. They identified only 2 of the 23 other-STEM cases and 6 of 135 chat/instruction cases. The older source-and-keyword classifier labeled everything but agreed on only 332 of 400. Neither rule is a reliable automatic admission policy. The [full results][annotations] include per-task precision, recall, denominators, and the six adjudications.

Sampling equally from the eight sources does not estimate the actual mix of a deployment. The 375 eligible cases are not evidence that 93.75% of training tokens will be usable. No answer lengths, target responses, or feature tensors were measured in this pass.

## Readback and next step

The [independent readback][readback] found no violations in 24 checks. A second implementation reproduced the split hash for all 715,334 new assignments. It also located all 400 audited prompts in the original files. The [negative controls][negative] rejected an empty substitute parent scan, a moved historical test family, and labels from a different sample.

The final screens replaced two preliminary review cases. Both replacements received new independent reviews. The other 398 labels were reconciled by source address, family, original text, and preceding messages; 285 local display IDs changed. Every published label is bound to its packet, rubric and reviewers. The [release receipt][release] records the files and hashes. The release is local, not a public upload.

The [first 10M reserve](openperfectblend-first-10m-reserve.md) uses the frozen splits and targets review where other STEM was underrepresented. Before paid scale-up, qualify native capture, trainer readback, and the exact 10M stop on a small segment as described in the [preparation plan][qualification].

[structure]: openperfectblend-generation-capture-prep.md#what-is-ready
[split]: openperfectblend-generation-capture-prep.md#how-to-select-the-first-batch
[family-ledger]: ../../artifacts/datasets/open-perfectblend/af60f3c-family-audit-v1/families/family_receipt.json
[public-benchmark]: https://huggingface.co/datasets/RedHatAI/speculator_benchmarks/tree/2ae86affa2cb97a972b7fc681dd51c04fbff083e
[annotations]: ../../artifacts/datasets/open-perfectblend/af60f3c-family-audit-v1/annotations/annotation_audit.json
[readback]: ../../artifacts/datasets/open-perfectblend/af60f3c-family-audit-v1/annotations/readback.json
[negative]: ../../artifacts/datasets/open-perfectblend/af60f3c-family-audit-v1/annotations/adverse_controls.json
[release]: ../../artifacts/datasets/open-perfectblend/af60f3c-family-audit-v1/release.json
[qualification]: openperfectblend-generation-capture-prep.md#hard-stop-after-each-10m
