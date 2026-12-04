# First 200 native capture families

The interrupted pilot retained 161,064 verified training positions from 91 complete replies. It attempted 121 of the fixed 200 families. The posted pilot cost at readback was $31.70, including the failed startup and the CPU check. The ten-worker decision requires the full calibration.

## First startup

The worker refused the mounted `chat_template.jinja` because the requested path and its resolved path differed. It did not open the generation engine. The second phase did not launch.

Independent readback found eight files totaling 4,907 bytes. There were no generation acknowledgements, accepted markers, or feature tensors. The two source queues still had 200 unattempted families. The [partial measurements][partial] contain no price per million. Modal posted $0.05720432 for the stopped application.

## Replacement preflight

The trusted target directory on Modal resolves from `/weights/weights/target` to an internal directory on the same read-only weights volume. The collector used its output-file rule on this input. The [fix][fix] resolves mounted weight paths inside the target directory, then checks the original expected contents. The rules for capture outputs and queue files still reject aliases.

A CPU-only function ran the corrected verifier on the same Modal image and weight volume. It reproduced the original refusal, checked all seven model asset hashes and the size, metadata hash, and recorded ETag of all 62 weight shards. It neither loaded the model nor requested a GPU. [Mounted file evidence][probe]

The replacement uses a new capture identity and a distinct output volume. It cannot claim any positions from the first startup. The operator allowed one replacement startup within the same pilot and cumulative ceilings, with at most two concurrent four-H200 workers.

## First retained pilot reply

The first worker stopped after saving one complete reply. A separate process downloaded and reopened the tensor. It verified 1,483 reply positions, excluded 473 prompt tokens, and reproduced the engine's top choice at all three probes, including the terminal token. [First tensor readback][first]

The provider reported zero remaining tasks for that worker. Only then did the controller submit the [two collection calls][pair]. Independent readback found the same acceptance marker and tensor after restart. There was only one enqueue for this turn.

## Collection stopped when the client disconnected

Modal reported that the attached local client disconnected. Both collection workers stopped before they returned a result. The first attempt to read the volume failed while listing its contents, before transferring file data. The recovered transfer verified 548 files totaling 4,297,719,157 bytes. The download used the existing readback allowance and no new GPU call. [Transfer receipt][transfer]

| Shard | Families attempted | Families not started | Retained replies | Fresh reply positions | Openings without a final result |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 70 | 30 | 56 | 88,536 | 16 |
| 1 | 51 | 49 | 35 | 72,528 | 16 |
| Total | 121 | 79 | 91 | 161,064 | 32 |

The 91 replies include two follow-ups. Both frozen openings longer than 2,048 tokens were among the 32 interrupted requests. Their prompts and seeds survived, but no final token sequence or feature tensor was saved for them. The [native reader][partial-v2] withheld the scale forecast. The [posted charges][cost-v2] include all four GPU calls and the CPU mount check.

The operator authorized two detached continuation calls with up to 80 minutes each and a $69 reservation within the original $108 pilot ceiling. Their scope is the same fixed cohort: preserve all 91 accepted replies, retry only the 32 unsaved openings with the original seeds, then process unattempted families and eligible follow-ups. A retry does not create another family or give double credit for a token. The ten-worker wave remains unapproved.

## Detached calibration calls

Modal acknowledged both calls in [one detached app][tail-app]. Shard 0 starts with 30 untouched openings and 16 retries. Shard 1 starts with 49 untouched openings and 16 retries. Each call uses four H200s. The [call receipt][tail-calls] identifies each one so the observer can reconnect without submitting new work.

The [reservation][tail-funding] brings pilot liabilities to $104.52 and cumulative experiment liabilities to $145.17. These amounts include the full $69 reservation. The provider had posted $31.70 for the pilot when the controller submitted the two calls.

## Offline handoff for the ten shards

The [shard writer][writer] can continue from verified pilot records without regenerating their replies. The [merger][merge] reopens the original tensors and publishes one trainer-readable manifest. A local fixture crossed the 1M target at a whole-family boundary and saved 1,015,808 positions. Restarting it submitted no further request.

A separate ten-root fixture merged 14 replies and allowed the trainer to reopen all 112 positions. These checks used synthetic model outputs and give the pilot zero training credit. The writer does not start a cloud job. A live deployment needs a single owner per shard across hosts. [Fixture evidence][offline]

[partial]: ../../artifacts/runs/glm53-batch001-calibration/partial-observations.json
[fix]: ../../gpu/modal_workers/calibration_engine.py
[probe]: ../../artifacts/runs/glm53-batch001-calibration-v2/read-only-target-probe/mounted-target.json
[first]: ../../artifacts/runs/glm53-batch001-calibration-v2/independent-first/independent-first-reader.json
[pair]: ../../artifacts/runs/glm53-batch001-calibration-v2/control/collect/phase.intent.json
[writer]: ../../gpu/modal_workers/native_wave_writer.py
[merge]: ../../gpu/modal_workers/native_wave_merge.py
[offline]: ../../artifacts/runs/glm53-batch001-calibration-v2/offline-writer-validation/independent-merged-readback.json
[transfer]: ../../artifacts/runs/glm53-batch001-calibration-v2/readback-recovery/verified-transfer.json
[partial-v2]: ../../artifacts/runs/glm53-batch001-calibration-v2/partial-observations.json
[cost-v2]: ../../artifacts/runs/glm53-batch001-calibration-v2/accounting/combined-finance.json
[tail-app]: ../../artifacts/runs/glm53-batch001-calibration-tail/control/app.json
[tail-calls]: ../../artifacts/runs/glm53-batch001-calibration-tail/local-execution/observer-started.json
[tail-funding]: ../../artifacts/runs/glm53-batch001-calibration-tail/funding-handoff.json
