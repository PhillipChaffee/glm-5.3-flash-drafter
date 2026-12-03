# Arm A: one-pass feature capture and cost scenarios

On December 2, 2026, vLLM 0.34.0 generated a response with `zai-org/GLM-5.3-Flash` and saved raw-mean Arm A features in the same run.
The saved features matched the live target. The pricing benchmark did not produce a usable token count, so the combined prices below are scenarios.

## Compute budget for one drafter

The percentages mean additional wall time per usable training token compared with historical generation alone.
They are sensitivity assumptions, not measured slowdowns or bounds. Each combined column includes generation, feature capture, and drafter training.

| Fresh supervised tokens | Training exposures | No extra time | 25% more time | 50% more time | Previous two-pass estimate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5M | 5M | $275 | $331 | $386 | $431 |
| 10M | 10M | $550 | $661 | $773 | $862 |
| 50M | 50M | $2,751 | $3,307 | $3,863 | $4,312 |
| 100M | 100M | $5,502 | $6,614 | $7,726 | $8,624 |
| 10M | 50M | $972 | $1,084 | $1,195 | $1,285 |

In the last row, the drafter sees the same 10M tokens five times. The target generates the data only once.

- Historical generation produced 313,154 usable training tokens in 2,375.59 seconds, or 131.82 usable tokens/s. Held-out tokens and rejected responses do not count.
- The new worker requests four H200s, eight CPU cores, and 96 GiB of RAM. Together they cost $21.10/hour at [Modal list prices][prices].
- At the historical generation rate, that node would cost $44.47 per million fresh usable tokens. Training adds about $10.56 per million training exposures, extrapolated from the same-width Arm A pilot.
- The previous two-pass preparation estimate was $75.68 per million fresh tokens. It included a 52-vector capture and did not include CPU and RAM for data preparation. It is a planning reference, not a matched benchmark.
- To beat that estimate, the combined process must sustain **more than 77.46 usable training tokens/s through the completed feature write**. Storage, additional evaluation, and retries are separate.

## What passed

On a 55-token prompt the target generated 16 tokens. It saved 70 input positions, each with three BF16 vectors of width 4,096.
An independent worker read the completed streams at decoders 42, 43, and 44 during the same forward passes. All three saved vectors matched bit-for-bit at every position.

The final-layer vector reproduced all 16 greedy next-token choices. The largest difference in the chosen token's log probability was 0.0076.
The final generated token has no feature row of its own. It remains a training label for the preceding row.

The original Transformers cache did **not** match closely enough to mix the datasets. Across the three layers its lowest same-position cosine similarities were 0.640, 0.631, and 0.685.
This pilot established native vLLM capture on the checked request. It did not establish cross-engine equivalence, drafter convergence, or production throughput.

## Why the measured price is unknown

The timed batch ran for 495.34 seconds. Its collector associated zero finished records with its 16 submitted prompts and wrote no reusable training examples.
The driver keyed its pending records by [internal queue IDs][queue] but compared them to [external output IDs][output]. Its cancellation call also used the wrong ID type.

Consequently the batch supplies no denominator for dollars per million usable tokens. It does **not** show that the model produced no responses.
The [corrected collector][collector] uses the live request map and aborts only unfinished internal IDs. Local tests cover out-of-order completions, cancellation, and unknown output IDs. It has not run on a paid GPU.

The three original attempts stopped. Modal reported **$17.64** against the original **$20** verification cap.
A later [diagnostic and its retry](arm-a-native-trainer-qualification.md) retained one 5,123-token reply. After a provider billing adjustment, the retry cost $8.32 with a cold start. The price per million across retained and rejected replies depends on the 200-family calibration.

The native verification run was `ap-IhDEIU3wuW78cUJ1hiOkEA`. The local directory `artifacts/runs/glm53-arm-a-combined-capture/` contains the evidence.
Use `native_gate_readback.json` for correctness, `raw-a-v3.json` for the failed timing result, `planning_scenarios.json` for the arithmetic, and `billing_closeout.json` for costs.

[prices]: https://modal.com/pricing
[queue]: https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/llm_engine.py#L286-L300
[output]: https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/output_processor.py#L405-L420
[collector]: ../../gpu/modal_workers/combined_requests.py
