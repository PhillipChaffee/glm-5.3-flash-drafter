# Speaker notes: I trained a GLM drafter. Was it faster?

Open [slides.pdf](slides.pdf) full screen. These notes follow the five pages.
The [case study](README.md) contains the method and sources for questions.
To change the slides, edit [index.html](index.html) and open it in a browser.
Print all five pages to PDF with headers and footers off. The stylesheet sets
the page size to 16:9.

## 1. The target kept 504 of 125,040 proposals

Start with the fraction. Those are real counters from 32 held-out prompts,
not a model-quality rating. The question for the talk is whether a smaller
model can save the target time by predicting its next tokens.

## 2. Sampled history and training labels can disagree

Use the diagnostic example: GLM sampled `10997` even though its first choice
was `279`. The next turn must see what GLM actually said. The training loss
asks a different question: which token did the teacher rank first?
This is why the collector saved the token IDs together with the features.

## 3. Count only the new reply

Move from 3,806 attempted rows to 3,379 complete replies. A row can produce
no reply or several turns. Counting only the current reply prevents the
trainer from getting credit twice for the same conversation history.
The collector kept the whole last reply. The trainer stopped inside a block
and saved the precise position for resuming.

## 4. Compare against the built-in predictor

Read the validation row first. The baseline that mattered was native MTP:
373.6 output tokens per second, compared with 183.8 for Arm A. On the
historical workload, it was 293.0 versus 159.6. The table pools actual
output tokens and elapsed time. It does not measure answer quality.

If asked whether Arm A lost to plain GLM, give both rounds. Arm A was
faster in the first validation round and slower in the second; native MTP
was faster in both. The 32 validation prompts were disjoint from training.
The 96 historical slots had been used before. Keep those workloads separate.

## 5. The next question costs less than another training run

The checkpoint restored and its export matched the saved parameters. That
does not tell us whether the two implementations make the same predictions.
The proposed next check is to compare their first draft token on identical
inputs. The run did not test whether 1.7 million rows would fix acceptance.

If asked what it cost, quote the scopes separately. The training and
benchmark operation had $108.68 posted. Preparing its data cost more:
$87.16 for the pilot and $2,151.69 for the ten-worker capture wave.
The [run record](evidence/run.json) gives the dates and the storage provision.

For an offline live demo, run `sqlite3 :memory: < reproduce.sql` from this
directory. The first table reproduces the chart; the last table shows how
often complete outputs actually matched.
