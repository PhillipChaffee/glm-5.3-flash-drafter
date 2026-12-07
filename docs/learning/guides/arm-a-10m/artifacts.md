# Where the checkpoint lives

The public [case study](README.md), [slides](slides.pdf), [evidence](evidence/README.md),
and [source archive][source] do not need a GPU or an account with the compute
provider. The following files remain in the owner's experiment storage.

| Artifact | Path inside the output volume | Bytes |
| --- | --- | ---: |
| Serving weights | `exports/10000000/A/model.safetensors` | 2,440,422,076 |
| Serving configuration | `exports/10000000/A/config.json` | 895 |
| Exact-resume checkpoint | `checkpoints/A/milestones/10000000/checkpoint.pt` | 9,858,869,322 |

The owner checked the file names and sizes on December 7, 2026. The original
export readback checked the weights against the sealed milestone. The
[run record](evidence/run.json) gives the three SHA-256 digests under
`exported_model_sha256`, `export_config_sha256`, and `checkpoint_sha256`.
The public repository does not provide access to the private volume.

## Retrieve a private copy

Use the authenticated Modal environment that owns the run. Set `ARM_A_VOLUME`
to the output volume name in the original run's `control/output-volume.json`.
From an empty local directory, download just the serving files:

```sh
modal volume get --env main "$ARM_A_VOLUME" exports/10000000/A/config.json config.json
modal volume get --env main "$ARM_A_VOLUME" exports/10000000/A/model.safetensors model.safetensors
shasum -a 256 config.json model.safetensors
```

Compare both digests with the run record. The serving export needs the pinned
target model. It omits the optimizer state. To preserve the option to resume
training, keep the entire milestone directory, its resume metadata and seal,
and the matching training feature cache. None of those downloads is necessary
to present the talk or recompute the numbers.

[source]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/tree/arm-a-10m-source-v1/experiments/arm-a-10m
