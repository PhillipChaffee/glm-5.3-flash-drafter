# Arm A native capture and exact checkpoint qualification

The 200-family calibration remains blocked. The full Arm A drafter resumed training exactly on CPU with synthetic hidden states. The live GLM diagnostic reached its deadline without saving a naturally stopped reply.

## What the live worker retained

One worker with four H200s attempted the Fortran opening from OpenPerfectBlend row 1067826 on December 3, 2026 UTC. The user authorized that opening and its first compatible follow-up. The offline check reproduced all 97 opening token IDs. The worker loaded the pinned chat template because the weights volume had a different copy.

Engine setup took 726.10 seconds. The worker reported `deadline_no_accepted_turn` after 1,320.12 seconds. The independent volume readback found an intent for the opening, no completion marker, and no feature file. The follow-up never started.

The worker requested only the final output. Neither the saved record nor the provider log gives the number of tokens decoded before the deadline. The attempt yielded zero fresh training tokens. Its cost per usable token is undefined.

Modal reported $7.79 for the attempt. Cumulative verification spend reached $25.42 against the $28.39 cap. The worker stopped with zero tasks, the reservation closed, and $2.97 remained after estimated storage. The [qualification receipt][receipt] records the exact charges and the readback.

The diagnostic volume contains 4,444 bytes of metadata. Its approved 30-day retention ends January 2, 2027 UTC.

## Capture contract

Use a train-only directory containing `native-capture.json` and its immutable connector files. The [producer and reader][reader] bind every file to its original engine token IDs, natural stop, family, split, domain, and capture recipe.

- For `P` prompt tokens and `G` emitted tokens, keep `P+G` IDs and `P+G−1` feature rows. Row `P−1` predicts the first reply token. The last row predicts the terminal token.
- Each row contains three BF16 vectors of width 4,096. Each vector is the unweighted mean of the four output streams from one of decoders 42, 43, and 44. The third vector, `M45`, supplies the teacher state before the final RMSNorm and vocabulary head.
- Train on the current reply only. Keep the sampled token in the conversation history. Use the teacher's most probable next token as the [cross-entropy target][objective], even when sampling chose a different token.

The same reader supplies the [training and evaluation worker][worker]. It filters records by split before loading tensors. The manifest order gives each sample a global index. Evaluation uses the recorded task domain.

## Stop and resume

One worker call has one cumulative exposure ceiling. When only three positions of an eight-position block fit, the optimizer uses those three. The checkpoint cursor stays at offset three in the original block. Continuation uses the other five with the original anchor, history, and position weights.

The [checkpoint code][checkpoint] saves the model, AdamW optimizer, random number generator states, cursor, and exposure count. It checks the data and training recipe before restoring a native run. The evaluator can read historical unversioned checkpoints. Their old training objective does not qualify them for restart.

At an exact ceiling, the worker seals `<checkpoints_root>/A/milestones/<exposures>/` and returns. Retrying a sealed endpoint does not read another training example. If the rolling checkpoint files are missing beside an existing milestone, the worker refuses to restart at zero.

For production, save and measure the named checkpoint at 10M supervised exposures, then stop. Repeat at each subsequent 10M only on explicit instruction. Native evaluation requires `milestone_exposures` and checks the requested milestone's metadata and weight digest. A new native run cannot skip the first 10M boundary. Running out of data early leaves the milestone incomplete.

## Numerical evidence on CPU

The full training test at `6e8f64c` used the published GLM embedding, vocabulary head, and final RMSNorm. A deterministic BF16 fixture supplied the hidden states. The raw-mean Arm A drafter had 1,220,203,393 trainable parameters.

| Check | Executed result |
| --- | --- |
| Exact boundary | Stopped after three positions in the first eight-position block. Continuation trained on offsets 3 through 7, then the terminal three-position block. All 11 positions appeared once. |
| Optimizer restart | A separate process reopened the checkpoint. Its final model, AdamW state, RNG, position trace, and loss matched the in-memory control with the same optimizer boundaries. The context projection changed on both updates. |
| Frozen target and evaluation | Both immutable checkpoints retained all three published frozen tensors byte for byte. At `ed2b95e` the evaluator reopened the distinct weights for 3 and 11 exposures by name. |
| Sampled history vs. teacher | The fixture's recorded IDs differed from the teacher's top choice at all 11 positions. The [loss and gradient test][gradient] matched the teacher target when the sampled token differed. |
| 10M counter | The [boundary test][boundary] started at 9,999,989 exposures. It stopped at 10,000,000 with the cursor at offset 3. It did not train on 10M tokens. |

The control applied the same two optimizer updates without restarting the process. A single unsplit AdamW update is a different comparison.

The CPU suite passed 255 tests with the pinned vLLM source available. The project passed 20 of 21 checks. The existing dead-code check still reports two unused fields in `glm_flash_drafter/offline_eval.py` at lines 56 and 57.

## What calibration still needs

The earlier [vLLM probe][capture] matched all three layers at 70 positions, but it discarded the tensor. The Transformers capture failed the compatibility check. Neither supplies a naturally stopped native record for training.

For another attempt, record when the engine accepts the request and how many tokens it decodes before the deadline. Keep partial counts out of the training totals. Budget generation time separately from cold startup. At the approved list prices, the measured startup time alone corresponds to $4.26. Another allocation requires new approval.

Qualification still requires a naturally stopped opening and a compatible follow-up built from that opening's accepted reply. Reopen the committed features independently and compare the teacher output with vLLM, including the terminal position. Run a local optimizer update and restart on those features before starting the 200 families.

## Local evidence

The [receipt][receipt] includes the hashes of the source records. The local files are under `artifacts/runs/glm53-arm-a-native-trainer-qualification/`. `cpu-proof/` holds the fixture trace and checkpoint comparisons. `live-readback/` holds the independently downloaded metadata. `live-billing.json` contains the provider's itemized charges.

`python artifacts/runs/glm53-arm-a-native-trainer-qualification/tools/verify_closeout.py.txt` recomputes the receipt from the saved files without a provider connection.

[reader]: ../../gpu/modal_workers/native_capture.py
[worker]: ../../gpu/modal_workers/stage3_train.py
[checkpoint]: ../../gpu/modal_workers/stage3_checkpoint.py
[objective]: first-drafter-recommendation.md#approved-loss-contract
[capture]: arm-a-combined-regen-capture-cost.md#what-passed
[gradient]: ../../tests/test_stage3_teacher_targets.py
[boundary]: ../../tests/test_exact_training_ceiling.py
[receipt]: arm-a-native-trainer-qualification.json
