# Evidence for the 10M Arm A checkpoint

These files contain measurements from the December 6, 2026 run. The
[extractor][extractor] checked the training, export, and benchmark receipts
against the separate provider readback. It then selected the fields below.
The SHA-256 values in [run.json](run.json) identify the original private
receipts. They do not substitute for their contents.

| File | What one record means |
| --- | --- |
| [timings.csv](timings.csv) | One engine, round, bucket, and concurrency. The 96 rows cover six engine passes. |
| [domain-probes.csv](domain-probes.csv) | Observed proposal counters for one engine and domain in a separate validation probe. |
| [qualification.csv](qualification.csv) | One requested rollback case and the output, stop, and depth observations it produced. |
| [run.json](run.json) | Capture counts, checkpoint and export digests, runtime pins, workload definitions, and dated costs. |
| [SHA256SUMS](SHA256SUMS) | Checksums of the four evidence files as published. |

`output_tokens` counts generated tokens. `elapsed_seconds` measures generation
wall time including prompt processing. `proposed`, `accepted`, and `cycles`
are sums of observed counter differences. Target-only has no drafter, so its
counts are zero and its acceptance rate is undefined. To reproduce a pooled
rate, sum the numerator and denominator separately before dividing.

`completion_classes` preserves exact output comparisons without publishing
text or token IDs. Each of its 32 digits corresponds to one prompt slot.
Compare the same digit position across engines or rounds **within the same
bucket and concurrency**. Equal digits mean equal token-sequence hash, token
count, finish reason, and stop reason. A digit has no meaning at another slot.

In `qualification.csv`, an empty field means the comparison does not apply
or the depth was not observed. `output_ok` is the recorded output-behavior
check. It does not imply the engine reached the requested stop or depth.

To verify the published copies, run the following from this directory:

```sh
shasum -a 256 -c SHA256SUMS
```

On Linux, `sha256sum -c SHA256SUMS` performs the same check.
Read [the case study](../README.md) for the offline SQL command.

[extractor]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/arm-a-10m-source-v1/experiments/arm-a-10m/extract_public_evidence.py.txt
