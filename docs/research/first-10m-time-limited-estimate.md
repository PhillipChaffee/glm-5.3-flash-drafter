# Step 5: price of the ten-shard capture

**Decision:** approve or decline up to **$2,522 of additional capture spend**, with a **$2,658 cumulative experiment ceiling**. The expected additional cost is **$1,643.07**. The operator approved preparing this estimate only. No production worker started, no money was reserved for the wave, and the current experiment ceiling is still $148.59.

## What the estimate buys

The [pilot](first-200-native-calibration.md) earned 513,103 unique reply positions toward the first 10M. This leaves **9,486,897** to collect. Divide the remaining work among ten train-only shards, with one four-H200 worker per shard and at most 40 H200s in use.

| Shard | Pilot positions credited | Positions still needed | Estimated families to attempt | Frozen families left |
| --- | ---: | ---: | ---: | ---: |
| 0 | 244,258 | 755,742 | 295 | 380 |
| 1 | 268,845 | 731,155 | 285 | 380 |
| 2 through 9, each | 0 | 1,000,000 | 390 | 480 |
| **Total** | **513,103** | **9,486,897** | **3,700** | **4,600** |

The estimate divides all 513,103 positions by all 200 attempted families: **2,565.515 positions per family**. It rounds family counts up separately for each shard. The ten local pricing indexes preserve the original admission order and exclude the 200 pilot families. Validation and sealed test stay separate.

## Expected bill and proposed limits

| Additional expense | Expected | Allowance under the proposed cap |
| --- | ---: | ---: |
| GPU, CPU, and memory | $1,612.46 | $2,418.70 |
| 30 days of volume storage | $21.19 | $31.79 |
| Download | $9.42 for one pass | $70.63 for up to five attempts |
| **Total** | **$1,643.07** | **$2,522, rounded up to whole dollars** |

Compute uses the full pilot compute bill, including startup, failed work, and retries: $87.16004256 × 3,700 / 200. The projected new volume is 235.4 GiB, including prompt and history rows. Storage and transfer use [Modal list prices](https://modal.com/pricing) without assuming free credits. No prior pilot expense is billed twice.

The proposed cap uses a 50% margin on compute and output size. At the measured rate, the wave needs about 76.4 four-H200 worker-hours. The longest shard takes about eight hours if all ten run together, before queueing, final download, and verification. The last settlement counted $135.91 in existing experiment liabilities; adding the proposed cap gives the $2,658 cumulative ceiling after rounding up.

## What a time limit changes

Both pilot workers reached their deadlines. The estimate gives zero credit to the 22 unfinished openings and their eight unattempted follow-ups. Seventeen of the cutoffs were code prompts. Code provided 34.2% of retained replies against the 40% target. The original audit remains partial.

The proposed policy uses collection windows of at most 80 minutes **inside** each shard's single detached call. Each worker can run for several windows. It keeps complete replies and never retries a reply cut off at a window deadline. Normally it finishes a family near 1M positions. The time, byte, and spend limits take precedence, even if a shard finishes short.

Only two shards supplied the measured yield. Applying each shard's yield to all ten gives examples of **$1,568 to $1,727** before the spending margin. These are sensitivity checks, not confidence limits. Repeated windows on warm workers and ten-way concurrent writes were not measured in the pilot.

If approved, verify window rollover and budget stops offline, then check current rates, liabilities, and GPU availability before dispatch. The approval would cover **at most ten GPU calls**, with no automatic retries. Training and evaluation require a separate decision.

[Price and per-shard limits](first-10m-time-limited-estimate.json) · [Independent arithmetic and queue check](../../artifacts/runs/glm53-batch001-time-limited-wave-estimate/independent-check.json) · [Pilot result](first-200-native-calibration-result.json)
