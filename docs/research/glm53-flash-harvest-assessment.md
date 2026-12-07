# Can the GLM-5.3-Flash harvest help the drafter?

Use the harvest as a source of prompts for a separate experiment. It provides **zero ready-to-train positions for the current 10M capture**. The title identifies the right model, but the released files contain text, not the model states our drafter consumes.

## What is in the files

I verified the published SHA-256 of the [four original round files and their provenance file][files]. The four round files contain 86,006 responses, 40,992 distinct final user prompt strings, and 246,034,910 reported completion tokens. The last number is the sum of the `tokens` column, not an array of token IDs. Register and thinking-mode views repeat these rows.

| Evidence | Consequence for our drafter |
| --- | --- |
| All four round files have the same ten columns: `id`, `register`, `lang`, `thinking`, `turns`, `temp`, `prompt`, `response`, `tokens`, `messages_json`. | No original sampled token IDs, stop-token IDs, teacher logits, or per-position hidden states. Our [native capture contract][native] requires the original IDs and three 4,096-wide vectors at each prediction position. |
| The response temperatures are 0.6, 0.8, 0.95 and 1.05. Only 22,016 rows have `thinking=true`. | This is a different response distribution from [our pinned recipe][recipe], which uses temperature 1.0, top-p 0.95, maximum reasoning effort and retained reasoning history. |
| The [harvester][collector] reconstructs reasoning tags for some replies and strips prior reasoning in its round-four conversations. The [template patch][template] changes the generation prefix when thinking is disabled. | Tokenizing the saved strings cannot prove which prompt and reply IDs the engine used. A recorded `finish=stop` still does not tell us which terminal token to supervise. |
| In round one, 27,589 of 46,611 responses landed exactly at the 1,600-token cap. The round-three provenance file includes 7,011 rows with no finish reason. | Do not assume every saved reply ended naturally. When using saved answers in a separate experiment, join on `(id,temp)` and require a known stop, no truncation and a complete reasoning chain when applicable. |

The [companion internals dataset][internals] reports aggregate activation measurements on a different quantization. It explicitly says the instrument did not record sequences or outputs. It does not supply the missing per-token tensors. The harvest is labeled MIT; the [card][card] identifies separate licenses for some underlying prompt material.

## Overlap with the frozen reserve

I compared SHA-256 hashes of exact UTF-8 user text. On the harvest side I included the final `prompt` and every user message in `messages_json`. On our side I used only the 7,367 previously stored user-text hashes across 6,000 frozen families. No held-out answers were read.

| Local split | Distinct families | Families with at least one exact user-text match | Matching opening on both sides |
| --- | ---: | ---: | ---: |
| Training | 4,800 | 24 | 20 |
| Validation | 600 | 3 | 3 |
| Sealed test | 600 | 3 | 2 |

These are counts of distinct local families, not harvest rows. They are a lower bound: paraphrases, reformatted prompts and related problems need not share an exact hash. The [dataset card][card] documents OpenPerfectBlend ancestry. Separately, the round-four provenance lists **417 distinct SWE-bench Verified issues**. Treating the whole harvest as independent evaluation data would be a mistake.

## Best first use

Round four's `code_edit` register contains **476 responses to 240 distinct prompts** from real source files. Forty prompts include a system message. All **200** remaining user-only prompts fit [our exact renderer][renderer], at 339 to 3,493 prompt tokens. This tests formatting and length, not eligibility for training. [Aggregate checks][aggregate] · [Prompt-length check][fit]

I would sample prompts from different repositories, check for copied files and near-duplicates against training, then regenerate the replies with the native collector. Keep this diagnostic outside the frozen tranche. It tests code editing without treating someone else's answer as ground truth.

Reusing the answers is a different experiment. A teacher-forced pass would feed re-tokenized text through our target and capture new features. It could avoid generating every answer token sequentially, but it would still require target compute. First verify feature and teacher agreement on a known native sequence; then compare dollars per usable position and held-out acceptance. Neither fidelity nor a speedup is established for this harvest. [Earlier feature comparison][parity]

[files]: https://huggingface.co/datasets/Zek-Takai/glm53-flash-harvest/tree/f912e86060f4b928ef2421d1398f3ea33c79c701/data
[card]: https://huggingface.co/datasets/Zek-Takai/glm53-flash-harvest/blob/f912e86060f4b928ef2421d1398f3ea33c79c701/README.md
[collector]: https://huggingface.co/datasets/Zek-Takai/glm53-flash-harvest/blob/f912e86060f4b928ef2421d1398f3ea33c79c701/prompts/harvest34.py#L58-L76
[template]: https://huggingface.co/datasets/Zek-Takai/glm53-flash-harvest/blob/f912e86060f4b928ef2421d1398f3ea33c79c701/prompts/patch_chat_template.py
[internals]: https://huggingface.co/datasets/Zek-Takai/glm53-flash-internals/blob/72423a15e6ac1812e2f9c128d0264d470453ae55/README.md#known-limits--open-items
[native]: arm-a-native-trainer-qualification.md#capture-contract
[recipe]: ../../gpu/modal_workers/calibration_contract.py#L170-L210
[renderer]: ../../gpu/modal_workers/calibration_history.py#L113-L134
[aggregate]: ../../artifacts/research/glm53-flash-harvest-f912e86/aggregate-check.json
[fit]: ../../artifacts/research/glm53-flash-harvest-f912e86/code-edit-fit.json
[parity]: arm-a-combined-regen-capture-cost.md
