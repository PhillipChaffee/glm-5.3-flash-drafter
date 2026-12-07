# Launch criteria for the first 10M native capture positions

The goal is ten train-only capture shards of about 1M fresh reply positions each. The diagnostic qualified a naturally stopped opening, its follow-up, and the trainer restart. Neither diagnostic reply advances the production queues. The user authorized a separate 200-family pilot. The ten-worker launch still requires a decision based on that pilot. [Run state][state] · [Opening and trainer][qualified] · [Follow-up][qualified-followup]

The follow-up check and the offline work on the collector can proceed in parallel:

```mermaid
flowchart LR
    A["Verify the saved follow-up"] --> C["Run 200 families on two workers"]
    B["Finish and dry-run the shard collector"] --> C
    C --> D["Measure yield, cost, and storage"]
    D --> E["Approve ten-worker capture"]
```

## What is already ready

- The frozen reserve has 4,800 training families in ten queues of 480. Validation and sealed test each have 600 separate families. The first 200 calibration families are already in the training queues. [Reserve and independent checks][reserve]
- The target generated an opening and saved the raw Arm A features in the same run. An independent reader reopened all 5,123 reply positions. The trainer's teacher reproduced the target's top choice at all nine checked positions. [Native readback][qualified]
- The full drafter stopped at 3 positions, resumed to 11 on those features, and matched the uninterrupted reference. The trainer can stop within a reply without requiring the capture worker to truncate that reply. [Checkpoint result][qualification]

## The completed live follow-up

The 5,245-token prompt includes the saved opening reply and the original second user request. A local review distinguished the Fortran program from its sample output. The earlier worker held this follow-up before submission. [Prepared follow-up][followup] · [Why the worker held it][held]

The [original worker][one-family] started at the opening. The successor-only worker submitted the saved follow-up with its frozen seed. Independent readback found 3,480 new reply positions, zero supervised history positions, and all nine teacher top choices correct. Both replies remain outside production accounting. [Qualification criteria][needs]

## The shard collector

The [paid diagnostic][single] accepts one GPU function and does not start other jobs. Its input names one family. Its 2 GiB volume limit was for that test. The checkout contains the [parallel dispatch helper][dispatch] and [batched request matcher][matcher], but no production collector connects the ten queues to a single training manifest. The remaining wiring is:

1. Give each worker its own train-only family queue and durable output directory. Pin the same target, tokenizer, prompt template, sampling settings, and raw Arm A features.
2. Batch independent families. Within each family, wait for the accepted previous reply before constructing the next prompt. If the next prompt no longer makes sense or cannot fit with the reserved output, hold that turn and keep the completed prefix.
3. Record each attempt, exact engine token IDs, stop reason, progress, and file hash. Verify the saved tensor independently. Count each complete current reply once; exclude prompt history, held-out records, truncations, and repeated attempts.
4. Resume from the saved cursor and reconcile unfinished writes. The [native sealer][sealer] handles one root and recipe. Add a controller that checks shard ownership, split, recipe, file hashes, and globally unique turn IDs before publishing one trainer-readable manifest. Follow the frozen admission order, independent of worker completion speed. Dry-run an interrupted write, a retry, and out-of-order completion before running the two calibration shards.

Use the same path for the two-worker pilot and the ten-worker launch. The live recovery and cost measurements need to describe the collector that will run at scale. [Per-turn capture and recovery contract][producer] · [Admission policy][admission]

## The 200-family calibration

Once the follow-up and the shard worker pass, set a calibration spend cap. Run two workers with four H200s each. One takes the fixed 100 families from shard 0 and one takes the fixed 100 from shard 1. These 200 training families contain 246 possible user turns. Keep valid production captures and their counts when scaling. A failed attempt costs money but adds no tokens. An unattempted family leaves the calibration incomplete. [Calibration membership][calibration] · [Counting rules][queue-notes]

Before scaling, reopen a mixed batch with short and long inputs and a compatible follow-up. Exercise interruption and recovery through the production collector and confirm that every completed turn appears once. Report the following from the two-worker run:

| Measurement | How it changes the launch decision |
| --- | --- |
| Fresh positions per attempted family | The 4,800 training families need about 2,083 positions each to reach 10M. About 417,000 after 200 is on pace. A lower yield changes the forecast; it is not an automatic failure. |
| Actual retained replies by task | Compare code, math, other STEM, and chat with the 40%, 30%, 20%, and 10% target by reply count. Report token shares separately. |
| Usable positions per second and dollars per million | Count only complete retained training replies after independent readback. Include time and spend on startup, rejects, and retries. |
| Bytes per usable position and peak storage | Include prompt and repeated history rows, writes in progress, and retained files. Size the production volumes from that measurement. |

Use all 200 attempted families in the yield denominator, including zero-yield families. If projected yield falls short, report the deficit and prepare a separately reviewed reserve extension before relying on more data. Alternates outside this release and families in the held-out splits are not automatic substitutes. [Reserve yield and alternates][reserve] · [Two-worker scale checks][pilot]

## Decisions and costs

The opening retry initially cost $8.27. Later billing added $0.04929425. The follow-up initially cost $6.81, bringing posted verification spend to $40.55. Both diagnostic reservations closed. The operator approved a pilot ceiling of $108 under a cumulative $148.59. The [pilot limits][limits] reserve $107.75, leaving room for earlier volume charges. The approval excludes the ten-worker wave. [Initial retry charges][billing] · [Operator decision][funding]

Use the calibration's measured cost per million positions and bytes per retained position for the wave budget. The earlier $632 capture scenario assumes 100 usable positions per second on each worker. Its 228.9 GiB storage floor covers only the three BF16 feature vectors for 10M reply positions. Prompt and history rows, token IDs, and temporary files need additional capacity. [Scenario and assumptions][price]

For the launch decision, quote the cost of collecting the positions still missing after calibration. Include cold starts, zero-yield attempts, and write time. Price storage, retention, and any transfer separately from GPU compute. Ten busy four-H200 workers cost about $211 per hour at the scenario's rates. The 50 GPUs available to the project cover the 40 requested; confirm availability when scheduling. [Worker rate][rate]

## Where the ten jobs stop

Each worker finishes a family near its 1M target and reports any overshoot. Preserve the last complete reply. A single controller combines the verified shard manifests for one Arm A drafter. The exact 10M limit applies to supervised training exposures: save, measure, and stop until the user authorizes continuation. Training and evaluation happen after capture. [Shard boundaries][shards] · [Trainer stop rule][stop]

[state]: ../../artifacts/datasets/open-perfectblend/batch-001/run-state.json
[reserve]: openperfectblend-first-10m-reserve.md#what-a-worker-receives
[qualified]: arm-a-native-trainer-retry.json
[qualified-followup]: arm-a-native-trainer-successor.json
[qualification]: arm-a-native-trainer-qualification.md#both-checkpoints-matched-the-uninterrupted-run
[billing]: ../../artifacts/runs/glm53-arm-a-native-trainer-qualification/retry-02/billing-settled.json
[funding]: ../../artifacts/runs/glm53-batch001-calibration/operator-pilot-budget.json
[limits]: ../../artifacts/runs/glm53-batch001-calibration/effective-pilot-limits.json
[price]: arm-a-10m-to-50m-checkpoint-cost.md#the-cost-of-collecting-new-tokens
[followup]: ../../artifacts/runs/glm53-arm-a-native-trainer-qualification/retry-02/held-followup-receipt.json
[held]: arm-a-native-trainer-qualification.md#why-the-follow-up-did-not-run
[needs]: arm-a-native-trainer-qualification.md#what-calibration-still-needs
[rate]: arm-a-combined-regen-capture-cost.md#compute-budget-for-one-drafter
[shards]: arm-a-10m-data-selection-and-sharding.md#split-families-first-then-distribute-work
[stop]: arm-a-native-trainer-qualification.md#stop-and-resume
[calibration]: ../../artifacts/datasets/open-perfectblend/batch-001/queues/receipt.json
[queue-notes]: ../../artifacts/datasets/open-perfectblend/batch-001/queues/README.md.txt
[pilot]: arm-a-10m-data-selection-and-sharding.md#before-going-from-two-workers-to-ten
[single]: ../../artifacts/runs/glm53-arm-a-native-trainer-qualification/retry-02/plan.json
[producer]: openperfectblend-generation-capture-prep.md
[admission]: ../../artifacts/datasets/open-perfectblend/batch-001/queues/admission/policy.json
[one-family]: ../../artifacts/runs/glm53-arm-a-native-trainer-qualification/retry-02/driver-sources/cap_worker.py.txt#L204-L239
[dispatch]: ../../gpu/modal_workers/common.py#L286-L325
[matcher]: ../../gpu/modal_workers/combined_requests.py
[sealer]: ../../gpu/modal_workers/native_capture.py#L190-L253
