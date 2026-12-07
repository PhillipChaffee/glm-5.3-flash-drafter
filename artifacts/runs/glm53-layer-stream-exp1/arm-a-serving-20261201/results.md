# Arm A serving speed on GLM-5.3-Flash

Arm A produced 219.58 output tokens/s in the two rounds shared by all five engines. Across 4 matched rounds its throughput was +0.37% relative to G.

Four H200s, vLLM 0.34.0. The five engines used the same 96 tokenized prompts. Each pass tested batches of 1, 4, 16, and 32. Greedy generation produced up to 64 output tokens per prompt. The long-context prompts in this run had 4,096 to 5,708 input tokens.

## Two rounds shared by every engine

| Engine | Output tokens | Timed seconds | Output tokens/s | Speed vs target only |
| --- | ---: | ---: | ---: | ---: |
| target_only | 48,892 | 163.88 | 298.35 | 1.000× |
| native_mtp | 48,978 | 114.17 | 428.98 | 1.438× |
| A | 48,928 | 222.83 | 219.58 | 0.736× |
| B | 48,994 | 227.72 | 215.15 | 0.721× |
| G | 49,034 | 224.64 | 218.28 | 0.732× |

The rate is total generated tokens divided by total time inside generation, including prompt processing. It excludes model loading and the warmup request. It is aggregate throughput, not single-request latency.

## Arm A against each custom drafter

| Comparison | Matched rounds | A tokens/s | Other tokens/s | Pooled A difference | Per-round A differences |
| --- | ---: | ---: | ---: | ---: | --- |
| A vs B | 2 | 219.58 | 215.15 | +2.06% | +0.30%, +3.82% |
| A vs G | 4 | 219.66 | 218.84 | +0.37% | +0.59%, +0.60%, +0.10%, +0.20% |

The first two rounds ran in forward and reverse order. Comparisons within 1% or with opposite signs across these rounds qualified for up to three extra matched rounds within the reservation.
Additional rounds stopped because there was insufficient reserved time for another complete paired round.

## Throughput by bucket and concurrency

| Bucket | Concurrency | Target only | Native MTP | A | B | G |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chat | 1 | 127.17 | 213.17 | 96.30 | 95.61 | 95.82 |
| chat | 4 | 407.39 | 536.28 | 244.72 | 244.49 | 244.24 |
| chat | 16 | 970.76 | 1198.38 | 640.46 | 638.96 | 636.93 |
| chat | 32 | 1679.03 | 2083.73 | 959.30 | 954.71 | 937.63 |
| code | 1 | 115.70 | 202.88 | 90.70 | 90.09 | 90.40 |
| code | 4 | 258.13 | 446.40 | 227.60 | 196.22 | 222.07 |
| code | 16 | 1026.56 | 1172.01 | 654.67 | 659.99 | 654.32 |
| code | 32 | 1524.68 | 1972.90 | 924.50 | 928.12 | 929.73 |
| long_context_4k_48k | 1 | 116.22 | 145.17 | 78.59 | 78.27 | 78.96 |
| long_context_4k_48k | 4 | 305.66 | 361.93 | 243.40 | 238.06 | 241.62 |
| long_context_4k_48k | 16 | 771.31 | 891.18 | 609.85 | 593.06 | 595.18 |
| long_context_4k_48k | 32 | 1014.54 | 1240.68 | 851.58 | 815.58 | 862.69 |

## Verification and cost

- A passed 25 rollback cases. Exact parity was required in the 15 greedy cases.
- All 5,376 timed requests returned a nonempty completion and ended at a stop or the token limit.
- Exact output agreement is reported separately; throughput counts the tokens each engine actually generated.
- native_mtp vs target_only: 263/768 prompt outputs had identical token IDs.
- A vs target_only: 220/768 prompt outputs had identical token IDs.
- B vs target_only: 224/768 prompt outputs had identical token IDs.
- G vs target_only: 213/768 prompt outputs had identical token IDs.
- A vs B: 398/768 prompt outputs had identical token IDs.
- A vs G: 755/1,536 prompt outputs had identical token IDs.
- target_only vs repeat: 188/384 prompt outputs had identical token IDs.
- Passing the rollback cases does not establish identical outputs on the timed workload. Even the target-only engine did not reproduce every greedy output across rounds. These measurements establish throughput on these inputs, not equivalent output quality.
- Estimated compute at ledger rates: $25.92 including export. A's exported checkpoint adds 2.273 GiB on the experiment volume.

Sources: [raw measurements](result.json), [rollback](gate4a.json), [export](export.json), [compute receipt](compute_receipt.json), [machine-readable summary](summary.json).
