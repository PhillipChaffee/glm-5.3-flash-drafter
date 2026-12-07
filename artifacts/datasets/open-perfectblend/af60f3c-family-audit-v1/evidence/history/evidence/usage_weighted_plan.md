# Compare usage-weighted means with raw means for arms A, G, and B

## Question

Does a usage-weighted mean improve a drafter relative to the same arm trained with `raw_mean`?
Compare A with A, G with G, and B with B. Keep the prior controls and reports intact.

## Fixed weights

Use the [stream usage overview](../../research/glm-5.3-flash-stream-usage-by-layer.md), supplied with the experiment.
It averages attention and FFN read and write shares over 11 word tokens from two prompts.
These shares suggest a weighting to test. They do not measure usefulness for predicting the next token.

| Zero-indexed decoder | Used by | S0 | S1 | S2 | S3 | Divide by |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | B | 25 | 58 | 16 | 1 | 100 |
| 17 | B | 3 | 8 | 61 | 29 | 101 |
| 26 | B | 1 | 26 | 33 | 40 | 100 |
| 35 | B | 16 | 18 | 31 | 35 | 100 |
| 41 | G | 26 | 42 | 18 | 14 | 100 |
| 42 | A, G | 29 | 34 | 14 | 24 | 101 |
| 43 | A, G | 49 | 25 | 5 | 22 | 101 |
| 44 | A, B | 24 | 34 | 10 | 32 | 100 |

For decoder `i`, combine its completed **output** streams in S0, S1, S2, S3 order.
Multiply each vector by its normalized coefficient and add in float32. Cast the single result to the drafter feature dtype.
A keeps layers `42,43,44`, G keeps `41,42,43`, and B keeps `8,17,26,35,44`, in that order.
Each layer still supplies one 4,096-element vector. Keep the raw layer-44 teacher state, final RMSNorm, logits, and inference state unchanged.

## Matched training and offline evaluation

1. Mount `glm53-layer-stream-exp1-cache` read-only. The surviving `/cache` contains individual streams at all eight decoders.
   Its index covers the first 105 journal turns and 419,920 positions. The original capture covered 107 turns and 447,981 positions.
2. Recheck the ordered training token IDs, masks, and validation families against the saved journal.
   The two missing turns are training examples after the old cutoff. The pilot reaches 250,001 supervised tokens at step 1,956 on journal record 91, counting from zero.
   All 5,482 eligible validation anchors and seven censored blocks remain.
3. Train three new checkpoints from the original initialization, with the same projection weights as the corresponding raw arm, seed, optimizer, token order, and exposure.
   Match initialization hashes to the old runs. Use separate checkpoint identities. Do not fine-tune the finished raw checkpoints for additional steps.
4. Re-evaluate the three saved raw checkpoints on the same held-out anchors. Reconcile with the old scores before comparing the treatments.
   Report weighted minus raw for `S_tau`, first-token survival, and survival at all eight positions. Resample paired families.
   Weight each sampled family by its eligible anchor count so that the confidence interval estimates the same quantity as the pooled score.
   Reject non-finite distances. Compare the final training cursor, AdamW settings, historical per-family scores, and position-level control results before timing.

The initial runner stopped A and G when historical raw `S_tau` differed by more than `0.000010` absolute.
That tolerance did not come from repeat measurements. It was not a threshold for a useful improvement.
Following the operator's direction, train both arms and keep those failures on record.
For the treatment effect, use the fresh raw score on the same inputs as the weighted score.
Check checkpoint identity, token and teacher equality, layer ordering, masks, finite values, and validation families directly.
Repeat raw measurements and report numerical drift. If drift is comparable to the weighted gain, do not use that gain to rank the arms.

## Serving comparison

1. Feed vLLM the same weighted feature used in training. Capture completed streams before their ordinary mean.
   In vLLM 0.34.0 the auxiliary path reconstructs intermediate streams, but the last decoder contracts its four streams inside the layer.
   Capture that final weighted feature separately for A and B. The target still consumes the ordinary mean.
2. Compare features delivered to the drafter with a reference sum for each selected layer. Include prefill, decode, and the final layer.
   Check that uniform coefficients reproduce the raw path. Verify greedy target logits and rollback with target-only repeats before timing.
3. Run the raw and weighted variants of each arm on the same four H200s. Keep the target-only and native MTP baselines.
   Use the saved 32 prompts per bucket, batches of 1, 4, 16, and 32, and up to 64 generated tokens. Custom arms propose eight tokens.
4. Alternate engine order and measure complete paired rounds. Report generated tokens divided by timed seconds, per-bucket results, round-to-round differences, and exact token-output agreement.
   Count observed draft acceptances if the runtime exposes them. Report missing counters as unavailable.
   Compare output agreement against repeated target-only decoding: the previous baseline reproduced only 188 of 384 complete outputs.
5. Report all three pairs, including regressions. A gain in offline `S_tau` is not a serving speedup.
   Treat a throughput difference within 1% as a practical tie on this workload unless repeat runs resolve a decision-relevant difference.

## Cost and evidence

Use a new experiment ID, `glm53-usage-weighted-exp1`, with its own ledger, output volume, and hard cap.
Count new compute and incremental storage, including failed attempts. Do not charge existing weights or the old cache to this study.
Reserve before each paid stage, bound worker timeouts, and stop if the next stage does not fit.

The previous training attempts for A, G, and B together cost about $27. The last live comparison cost $25.92.
The new comparison also needs a weighted capture implementation, qualification, and more engine passes.
The approved ceiling for this pilot is $125, including incremental storage.
Modal's [current price](https://modal.com/pricing) is $4.9896 per H200-hour, above the historical ledger rate.
Reconcile the experiment's own app IDs against provider charges before reserving another stage. Include a margin for billing delays.
Archive the new checkpoints and reports before releasing temporary storage. Never delete the source cache or the original raw controls.
