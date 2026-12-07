# I trained a GLM drafter. Was it faster?

I trained a small model to guess what GLM-5.3-Flash would say next. On 32
held-out prompts, GLM accepted 504 of its 125,040 proposed tokens. My drafter
produced 183.8 output tokens per second. GLM's built-in predictor produced 373.6.

[Present the five-slide PDF](slides.pdf) · [Editable HTML slides](index.html) · [Speaker notes](talk.md) ·
[Reproduce the measurements](#reproduce-the-measurements) · [Experiment source][archive]

## Why count accepted tokens?

A drafter proposes tokens. The larger target model checks those proposals and
decides which ones to keep. If the target accepts several tokens at once, it
can do less work for the same output. If it rejects nearly everything, it
still pays to run the drafter.

I compared three ways to serve the same target. Target-only decoding runs GLM
without a drafter. Native multi-token prediction (MTP) uses GLM's own predictor
to propose one token. My five-layer drafter, Arm A, proposes up to eight. It
uses three context features from GLM: the raw means of its four residual streams
after decoders 42, 43, and 44, counted from zero. [Model and training code][archive]

## What counted toward 10 million?

I started with user turns from [OpenPerfectBlend][dataset] and let the pinned
[target model][target] generate new replies. The collector saved the original
token IDs and target features together. It attempted 3,806 distinct training
rows. Of those, 3,373 yielded a complete reply. Six follow-ups brought the
total to 3,379 replies.

The pilot supplied 513,103 unique reply positions. Ten capture workers added
9,491,333, for a total of 10,004,436. A complete reply counted through its final
stop token. Prompts, previous replies repeated as context, and unfinished
generations earned no credit. [Capture counts and source digests](evidence/run.json)

One diagnostic showed why saving the token IDs matters. At reply position 34
(counting from zero), GLM sampled token `10997`, but its most probable token
was `279`. The next turn needed `10997` as history. The cross-entropy loss
needed `279` as its label. Reconstructing the teacher's prediction from the
saved features recovered `279`. This was a diagnostic, outside the training set.

Training stopped at exactly 10,000,000 supervised exposures, one use of a
reply position per exposure. The remaining 4,436 positions stayed in the
capture. The trainer reloaded the checkpoint at update 78,216. A separate
process checked all 62 tensors in the serving export. [Run record](evidence/run.json)

## What happened in serving?

I ran two rounds on the same four H200s with vLLM `0.34.0`. The first round
ran target-only, native MTP, then Arm A. The second used the reverse order.
Every engine received the same prompt IDs, used greedy decoding, and generated
up to 64 tokens per request. Each round tested 1, 4, 16, and 32 simultaneous
requests. Timing included prompt processing and generation, after warmup.

| Workload | Target-only | Native MTP | Arm A | Arm A proposals accepted |
| --- | ---: | ---: | ---: | ---: |
| 32 held-out validation prompts | 204.1 | 373.6 | 183.8 | 504 of 125,040 (0.40%) |
| 96 historical serving slots | 203.1 | 293.0 | 159.6 | 844 of 379,504 (0.22%) |

Speeds are output tokens per second: total output tokens divided by total
timed seconds, not an average of rates. The 96 slots are a previously used
serving workload. They are separate from validation and are not a final test.
The sealed test received no requests. [All 96 timing measurements](evidence/timings.csv)

On validation, native MTP was 2.03 times as fast as Arm A. Arm A beat
target-only in the first round (182.8 versus 170.9) and lost in the second
(184.8 versus 253.4). Pooling the rounds put Arm A 10% below target-only.
The evidence supports using native MTP on this workload. Two rounds do not
establish a general speed difference between Arm A and target-only.

The counters help explain the serving result. Arm A sent eight proposals per
verification cycle on validation, but averaged only 0.032 accepted tokens per
cycle. Native MTP averaged 0.913 accepted tokens per cycle with one proposal.
A separate probe on 13 validation coding prompts accepted none of Arm A's
6,552 proposals. That probe does not measure whether the target solved the
coding problems. [Per-domain counters](evidence/domain-probes.csv)

## What the checks did and did not prove

All 25 qualification cases passed their output-behavior checks. Only two
cases actually reached the requested rollback depth, the number of proposed
tokens discarded after verification. Both discarded all eight proposals.
Arm A reached none of the 12 requested stop tokens. A case that never reached
its requested stop cannot prove recovery at that stop. [Qualification cases](evidence/qualification.csv)

On the timed validation prompts, Arm A matched the full target-only completion
in 84 of 256 comparisons. Target-only matched its own other round in 65 of
128 comparisons. The output comparisons do not establish identical results
across engines. They also do not establish which answer was better.

## Why I stopped here

At the final benchmark readback, the provider had posted $108.68 against
the $200 training and benchmark cap. The earlier capture pilot and ten-worker
capture had separate posted charges of $87.16 and $2,151.69. Those
figures are dated billing observations, not an all-in invoice. [Cost scopes](evidence/run.json)

The [Red Hat model card][redhat] describes a much larger recipe: 1,731,254
regenerated rows, 1,723,733 valid examples, and three training epochs. Its
preview checkpoint came from the end of epoch two. Its context features,
optimizer, and reasoning-effort mix also differed from mine. Those row
counts are not supervised token counts, and this run did not test a minimum
data requirement.

Before paying for more data, I would feed the same saved features and token
history to the training code and the serving drafter. Do they predict the
same first draft token? A mismatch would give me a specific bug to investigate.
Agreement would leave data scale as one hypothesis. I have not run that check.

## Reproduce the measurements

From the repository root, run these commands in a shell with SQLite 3.37 or
later. They read the published tables and do not contact a provider:

```sh
cd docs/learning/guides/arm-a-10m
sqlite3 :memory: < reproduce.sql
```

The output includes the pooled results, separate validation rounds, and exact
completion agreement. The [evidence guide](evidence/README.md) explains each
column and how to verify the file hashes. The [tagged implementation][archive]
preserves the capture, training, export, and benchmark code. The public
package reproduces the analysis. The [artifact inventory](artifacts.md) identifies
the private serving export and exact-resume checkpoint.

[archive]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/tree/arm-a-10m-source-v1/experiments/arm-a-10m
[dataset]: https://huggingface.co/datasets/mlabonne/open-perfectblend/tree/af60f3c18201652a83a93f46fcfee1b646ba3df7
[target]: https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c
[redhat]: https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark/blob/738c283a7e860d7dafce5785161466bc556e5cae/README.md#training-details
