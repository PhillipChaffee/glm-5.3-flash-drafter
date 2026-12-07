# Cost to train Arm A to 10M, measure it, and continue to 50M

December 2, 2026. With the data ready, the historical training-rate estimate is $106 to reach 10M supervised token exposures and another $422 to reach 50M. The amounts add to $528 before evaluation.

An exposure is one supervised response position counted by the training loop. Four more passes over the original 10M give 40M more exposures without another target-generation run. Training once on 40M fresh positions instead requires another collection.

This estimate is for our Arm A drafter. [Red Hat's card][redhat] names three GB300 trays and three epochs, but gives neither billed GPU-hours nor a dollar cost.

## Budget at each decision

The table sets aside $30 to measure each checkpoint. Each row prices one measurement if the run stops at 10M and two if it reaches 50M. Totals use the [unrounded rates and inputs][receipt].

| Data available to the trainer | Train and measure at 10M | Additional: resume and measure at 50M | Cumulative at 50M |
| --- | ---: | ---: | ---: |
| Usable feature cache already available | $136 | $452 | $588 |
| Capture 10M fresh tokens, then reuse the same data | $768 | $452 | $1,220 |
| Capture 10M fresh tokens, then capture 40M more | $768 | $2,843 | $3,610 |

## What the training estimate covers

The [training pilot][training-rate] recorded 1,708 seconds between the first optimizer step and the checkpoint at 250,001 exposures. It used one H200 and three precomputed layer vectors. At $5.56 per trainer-hour, the projected training rate is $10.56 per million exposures, or 19 hours for 10M and another 76 hours for 40M.

That pilot used weighted Arm A, not the proposed compact raw-mean cache. The [older raw-A run][raw-pilot] read a [much larger cache][old-layout] and resumed across attempts. The $10.56 estimate covers the training interval, not fresh worker startup, retries, or a verified speed for the new reader. Time the first native training segment to replace it.

The [current reader][stream] stops at the end of one pass. Raising the token limit alone will not repeat a 10M cache. Add a repeatable epoch order and test [checkpoint reload][resume] before relying on four more passes. If continuing, set a cumulative target of 50M and checkpoint across the [24-hour function limit][timeout].

## What to measure at 10M

The $30 allowance per checkpoint covers a fixed validation sample, a serving comparison, and a correctness test of the exported checkpoint. These are estimates for a repeat of the pilot protocol on already-captured validation data.

| Measurement | Basis for the allowance |
| --- | --- |
| Offline acceptance: $1 | [Arm A evaluation][offline] took 434 seconds, or about $0.67 at the current trainer rate. Use about 5,500 eight-token blocks spread across held-out families. |
| Serving comparison: about $9 to $20 | Run [two matched rounds on 96 prompts][serving] for Arm A, target-only, and native MTP. [Six historical engine passes][passes] used 1,444 worker-seconds. Repeating a [slower instrumented round][slow] twice projects $19.38. These costs include engine startup. |
| Export and correctness: about $8 | The [export][export] cost less than one cent. The [25-case rollback check][rollback] took 1,294 seconds, or $7.49 at the current serving-node rate. It checks that decoding recovers correctly after rejecting a draft. |

Offline acceptance and the serving comparison together need about $22 if priced without the rollback check. The estimates do not include a third benchmark on the sealed final test. Repeating the serving comparison there costs about another $22; offline scoring alone is about $1.

Keep the training checkpoint with its optimizer and data cursor. Export a separate copy for serving. Stop the training worker while deciding whether to continue. Compared with running straight to 50M and measuring once, the staged plan adds one intermediate evaluation and the cost of pausing and resuming.

Measure draft-token acceptance on fixed validation families. Time Arm A, target-only, and native MTP on the same prompts at the concurrency you expect to use. Offline acceptance does not measure wall-clock speed. At 50M, repeat the matched test so the comparison with 10M means the same thing. Reserve the untouched final-test families for the chosen checkpoint.

If 10M already meets the serving-speed target, stop there. If validation is still improving, another pass over the retained data costs training compute alone. Use fresh families to address missing workloads or a widening gap between training and validation.

## The cost of collecting new tokens

For comparability with the [ten-shard plan][shards], use its example of ten 4×H200 workers at $21.10 per worker-hour. Assume each worker delivers 100 usable training tokens per second through storage readback after a 13-minute startup. The rate is an assumption. [Native extraction passed][capture]; combined throughput is still unmeasured.

| Collection decision | First 10M | Additional cost after 10M | Total capture cost |
| --- | ---: | ---: | ---: |
| Use the existing feature cache for both stages | $0 | $0 | $0 |
| Collect 10M fresh tokens and reuse them | $632 | $0 | $632 |
| Collect 10M, then collect 40M new tokens after evaluating | $632 | $2,391 | $3,023 |

The calculation bills ten initializations per collection wave. For each wave, multiply `$21.102912 / 3,600` by `(fresh tokens / 100) + (10 × 782.33 seconds)`. The worker-seconds include all ten workers; multiplying the result by ten again counts the same work twice.

The first 10M alone costs $779 to collect at 80 usable tokens/s per worker, or $534 at 120. Those are alternative rates, not a measured range. The two-worker qualification replaces the assumed rate with a first measurement.

Count time spent on rejects and on the fixed validation batch when measuring that rate, but count only retained training tokens in the denominator. A separate, larger evaluation-data collection needs its own budget.

The [earlier $661 estimate][prior-budget] included training and assumed capture took 25% longer than the historical generation pilot. It did not price ten cold starts individually. Use one set of assumptions throughout the budget.

Storage is separate. At [Modal list prices][rates], the three BF16 vectors alone cost at least $20.60 per full month for 10M training positions (228.9 GiB). The floor for 50M fresh positions is $103.00 per full month. Prompt rows, evaluation files, and checkpoints take additional space.

[shards]: arm-a-10m-data-selection-and-sharding.md
[capture]: arm-a-combined-regen-capture-cost.md#what-passed
[prior-budget]: arm-a-combined-regen-capture-cost.md#compute-budget-for-one-drafter
[rates]: https://modal.com/pricing
[redhat]: https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark/blob/738c283a7e860d7dafce5785161466bc556e5cae/README.md#training-details
[receipt]: ../../artifacts/runs/glm53-arm-a-combined-capture/10m_50m_checkpoint_scenarios.json
[training-rate]: ../../../usage-weighted-streams/artifacts/runs/glm53-usage-weighted-exp1/arm_a_training_cost_estimate.json#L21-L49
[raw-pilot]: ../../../layer-stream-selection-research/artifacts/runs/glm53-layer-stream-exp1/stage3_train_r2_A.json#L9-L20
[old-layout]: ../adr/0001-layer-stream-selection-protocol.md#3-reuse-experimentcache_tier_a_500k-for-stage-3-via-pytorch-raw_mean-fast-path
[stream]: ../../gpu/modal_workers/stage3_train.py#L427-L438
[resume]: ../../gpu/modal_workers/stage3_train.py#L402-L424
[timeout]: https://modal.com/docs/guide/timeouts
[offline]: ../../../layer-stream-selection-research/artifacts/runs/glm53-layer-stream-exp1/budget.json#L2589-L2596
[serving]: ../../../layer-stream-selection-research/artifacts/runs/glm53-layer-stream-exp1/arm-a-serving-20261201/results.md#L3-L26
[passes]: ../../../layer-stream-selection-research/artifacts/runs/glm53-layer-stream-exp1/arm-a-serving-20261201/result.json#L56-L116
[slow]: ../../../usage-weighted-streams/artifacts/runs/glm53-usage-weighted-exp1/serving_partial_records/progress.json#L2-L20
[export]: ../../../layer-stream-selection-research/artifacts/runs/glm53-layer-stream-exp1/arm-a-serving-20261201/export.json#L25-L30
[rollback]: ../../../layer-stream-selection-research/artifacts/runs/glm53-layer-stream-exp1/arm-a-serving-20261201/gate4a.json#L555-L571
