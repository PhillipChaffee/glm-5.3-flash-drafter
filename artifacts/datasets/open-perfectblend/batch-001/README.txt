FIRST 10M RESERVE, NOT GENERATED TRAINING DATA

Read release.json for checksums, selection_receipt.json for reviewable turn counts, and run-state.json for the zero-generation startup state. All paths here are relative to the local batch directory.

selection.parquet: offline ledger, 6,000 unique family IDs from the frozen split; includes ranks, provenance, and first held source turn. Only eligible, contiguous source prefixes appear in turns.parquet.
opening_tokens.parquet: 6,000 offline first-turn input token lists plus source and token hashes, not generated output.
data/train/shard-00.parquet through shard-09.parquet: training-only input records for ten logical shard owners. Opening user messages have offline token IDs. Follow-ups have original user text, coordinates, an explicit dependency and a stable per-turn seed; no historical assistant answer is present.
data/calibration/first-200.parquet: the first 100 families from each of training shards 0 and 1. This is a view of training input, not 200 extra families. Never process it a second time as a distinct batch.
data/validation/heldout.parquet and data/sealed-test/heldout.parquet: separately staged evaluation data. Do not mount held-out paths, shared offline indexes, or the reserve root in the trainer. Do not use final-test data to choose checkpoints.
queues/: manifest and recipe, stable IDs/seeds, per-shard order, 200-family calibration index, and independent validation/test indices.
queues/admission/training_order.parquet: use this precomputed admission order with the source files after calibration. It preserves shard ownership and the first 200 families, then interleaves whole families using source-reviewed follow-ups to track the desired reply mix. queue_order/train_order remain parent candidate-order fields.
verification/: production readback against pinned catalog, isolated held-out material, source ordering, review decisions, and offline ID hashes.
annotations/ and selection-evidence/: offline review provenance, hashes and dispositions. Keep flags, annotations, human/agent rationale, and task labels out of prompts.

The 40/30/20/10 split is a target for retained training replies, not token counts. Candidate order and approved source turns are fixed without target outputs. At runtime reuse the same committed family/turn key on retries, count rejected attempts in cost, and supervise only the newly completed reply. Keep follow-ups only when compatible with the regenerated history. Store exact engine input/output IDs rather than a re-tokenization of generated text.

Before paid scale-up, qualify a committed real native multi-turn capture, training reader/loss and exact 10M checkpoint stop/restart. After 200 actually attempted training families, count usable training tokens per attempt including zero yields; update the forecast from that observed value. Reaching a 10M checkpoint must not dispatch a later tranche.
