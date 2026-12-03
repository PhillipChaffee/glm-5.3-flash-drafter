# Arm A native capture and exact checkpoint qualification

Arm A trained on a saved GLM reply and resumed in a fresh process with identical results. A second worker continued from that same reply and saved 3,480 new tokens. Both turns belong to the diagnostic, outside the production queues.

## First attempt: no reply to train on

One worker with four H200s attempted the Fortran opening from OpenPerfectBlend row 1067826 on December 3, 2026 UTC. The user authorized that opening and its first compatible follow-up. The offline check reproduced all 97 opening token IDs. The worker loaded the pinned chat template because the weights volume had a different copy.

Engine setup took 726.10 seconds. The worker reported `deadline_no_accepted_turn` after 1,320.12 seconds. The independent volume readback found an intent for the opening, no completion marker, and no feature file. The follow-up never started.

The worker requested only the final output. Neither the saved record nor the provider log gives the number of tokens decoded before the deadline. The attempt yielded zero fresh training tokens. Its cost per usable token is undefined.

Modal reported $7.79 for the attempt. Cumulative verification spend reached $25.42 against the $28.39 cap. The worker stopped with zero tasks, the reservation closed, and $2.97 remained after estimated storage. The [qualification receipt][receipt] records the exact charges and the readback.

The diagnostic volume contains 4,444 bytes of metadata. Its approved 30-day retention ends January 2, 2027 UTC.

## Retry: one complete reply

The [retry][retry] used the same 97 opening IDs, generation seed, and capture settings. It had a 50-minute worker limit and a $20 cap. The engine took 11 minutes 29 seconds to start. After it accepted the request, it reported the first token at 10.2 seconds and the final output at 11 minutes 26 seconds.

The worker finished in 23 minutes 30 seconds. The GPUs stopped and the reservation closed. Modal initially reported $8.27 for the retry. The next billing report added $0.04929425, bringing the retry to $8.32 and cumulative verification spend at that point to $33.74. The earlier receipt retains the amounts available when the worker stopped.

An independent readback found one immutable tensor with 5,219 rows. The trainer matched all 5,123 reply positions to their preceding feature rows, including the final stop token. These positions belong to the diagnostic. The production reserve still counts zero.

The production teacher reproduced vLLM's top choice on all nine probes. At reply offset 34, GLM sampled token `10997` while its top choice was `279`. The trainer read `10997` as conversation history and reconstructed `279` as the cross-entropy target.

### Both checkpoints matched the uninterrupted run

The full Arm A drafter trained on the first 11 reply positions from the original 5,219 feature rows. It saved a checkpoint at position 3. A fresh CPU process reopened it, trained on positions 4 through 11, and saved the second checkpoint. The two stages took about two hours.

An uninterrupted CPU run applied the same two optimizer updates. The final weights, optimizer state, random number generator state, loss, and position trace matched bit for bit. Both saved checkpoints retained the published frozen target weights. The full [restart comparison][retry] took 3 hours 54 minutes, including the uninterrupted run. No GPU ran during this check.

### Why the follow-up did not run

The reply contained one Fortran program and a separate sample of its printed output. The checker counted both fenced blocks as candidate programs and held the second turn. It did not reach the time limit.

On local review, the program passed the existing checks for generating and printing 50 numbers. The 5,245-token follow-up input preserves the entire original reply, including the sample output. It fits the engine's context limit with the full output allowance.

### The successor-only run

A separate four-H200 worker used the saved 5,245 prompt IDs and the frozen seed. It generated only the follow-up. The reply stopped naturally after 3,480 tokens. Independent readback verified its predecessor hashes and all 8,724 feature rows.

The trainer counted positions 5,245 through 8,724 inclusive, including the new terminal token. It counted zero positions from the earlier conversation. The production teacher reproduced the engine's top choice on all nine probes, with a maximum log-probability error of 0.000014. Modal initially posted $6.81 for this allocation and reported zero remaining tasks. [Multi-turn readback][successor]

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

The earlier [vLLM probe][capture] matched all three layers at 70 positions. The retry also retained a naturally stopped native record. The older Transformers capture failed the compatibility check and remains separate.

The multi-turn diagnostic passed. For production, the two-shard collector must also preserve its first committed records across an interruption, independently verify the mixed batch, and measure yield and cost on the fixed 200 families.

## Local evidence

The local files are under `artifacts/runs/glm53-arm-a-native-trainer-qualification/`. The [first receipt][receipt] covers the synthetic checkpoint test and the empty first attempt. `retry-02/` contains the second attempt's original tensor, teacher checks, optimizer trace, checkpoint hashes, itemized charges, and prepared follow-up.

`python artifacts/runs/glm53-arm-a-native-trainer-qualification/tools/verify_closeout.py.txt` recomputes the receipt from the saved files without a provider connection.

[reader]: ../../gpu/modal_workers/native_capture.py
[worker]: ../../gpu/modal_workers/stage3_train.py
[checkpoint]: ../../gpu/modal_workers/stage3_checkpoint.py
[objective]: first-drafter-recommendation.md#approved-loss-contract
[capture]: arm-a-combined-regen-capture-cost.md#what-passed
[gradient]: ../../tests/test_stage3_teacher_targets.py
[boundary]: ../../tests/test_exact_training_ceiling.py
[receipt]: arm-a-native-trainer-qualification.json
[retry]: arm-a-native-trainer-retry.json
[successor]: arm-a-native-trainer-successor.json
