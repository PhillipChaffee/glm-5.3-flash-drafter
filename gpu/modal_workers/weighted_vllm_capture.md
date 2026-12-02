# Capture usage-weighted DSpark features in vLLM 0.34.0

Use the same GLM-5.3-Flash target for all six engines. Each arm needs two separate DSpark exports: its raw checkpoint and its usage-weighted checkpoint. The export selects the reduction. An independent engine argument identifies the expected arm and reduction.

| Arm | Zero-indexed completed decoders | vLLM auxiliary boundaries |
| --- | --- | --- |
| A | 42, 43, 44 | 43, 44, 45 |
| G | 41, 42, 43 | 42, 43, 44 |
| B | 8, 17, 26, 35, 44 | 9, 18, 27, 36, 45 |

## Prepare the exports and the isolated container

Add `drafter_capture_fields(arm, weighted=True)` to the root of the weighted drafter's `config.json`. For A, the fields are:

```json
{
  "target_layer_ids": [42, 43, 44],
  "glm53_usage_weighted_decoders": [42, 43, 44]
}
```

For the raw checkpoint, use `drafter_capture_fields(arm, weighted=False)`. Omit `glm53_usage_weighted_decoders` entirely. These are fields on `speculative_config.draft_model_config.hf_config`, not on the target or `speculative_config` itself. Preserve the other fields and weights from the corresponding export. Any explicit `eagle_aux_hidden_state_layer_ids` must contain the boundary IDs in the last column.

Include both `glm_flash_drafter` and `gpu` as importable Python packages in the container. Use Python 3.12 or later and a writable vLLM 0.34.0 wheel. Install the patch once in the isolated container, before importing the target or starting any engine:

```python
from gpu.modal_workers.weighted_vllm_capture import (
    audit_capture,
    capture_engine_kwargs,
    drafter_capture_fields,
    install_weighted_capture,
    verify_capture_workers,
)

patch_receipt = install_weighted_capture()
```

The installer authenticates `vllm/models/glm5next/common/model.py` against tag `v0.34.0`. Its pristine SHA-256 is `8c199d7ef5e4034b968c667ca4f52af0d777db5079a236b8c112d4beaa6d088f`. It replaces that file atomically in the container. Both forked and spawned tensor-parallel workers use the installed file. The receipt contains both file hashes and the wheel version. A second install accepts the identical patch.

## Qualify each pair

For each arm, use the same saved text prompt for the raw and weighted engines. Run this example once per checkpoint, outside the timed region. `target_path` and `drafter_path` refer to the mounted target and the chosen export. `prompt_token_ids` contains 2 to 128 tokens from the saved prompt.

```python
import json
from pathlib import Path

from vllm import LLM
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

arm, weighted = "A", True
mode = "weighted" if weighted else "raw"
engine = LLM(
    model=target_path,
    tensor_parallel_size=4,
    speculative_config={"method": "dspark", "model": drafter_path, "num_speculative_tokens": 8},
    **capture_engine_kwargs(arm, weighted=weighted, audit=True),
)
try:
    evidence = audit_capture(engine, arm, prompt_token_ids, weighted=weighted)
finally:
    engine.llm_engine.engine_core.shutdown()
    del engine
    cleanup_dist_env_and_memory()

report = {"patch": patch_receipt, "checkpoint": drafter_path, "capture": evidence}
Path(f"capture-{arm}-{mode}.json").write_text(json.dumps(report, indent=2) + "\n")
```

Collect `capture-{A,G,B}-{raw,weighted}.json`. The audit sends one greedy request with up to 20 generated tokens. Worker hooks run only during that request. For every selected decoder and tensor-parallel rank, the report identifies the request, positions, input tokens, dtype, and numerical errors for both phases.

- The worker distinguishes prefill from decode with the scheduler's `InputBatch.is_prefilling_np`. It records a decode step with scheduled draft tokens. It excludes dummy runs and profiling. The driver matches the worker request IDs and prefill tokens to the generated request.
- For an intermediate decoder, a hook on that decoder reconstructs its deferred post-operation from its returned state. For decoder 44, a hook reads the four completed streams before the final contraction.
- If sequence parallelism shards token rows, the audit gathers the independent reference streams across ranks and removes padding. It compares each ordered slot at the actual DSpark `model.fc` input against the reference for the same rows.
- The reference multiplies each stream by its integer share and sums in float64. The comparison allows float32 accumulation and one final rounding to the feature dtype. Uniform coefficients must reproduce the native mean exactly. Each weighted slot must differ from that mean somewhere in each phase.
- The worker also checks the actual input to the target's final RMSNorm against the raw final mean, including for G. The audit does not measure logits or state recovery.

If a rank, phase, layer, or projection is missing, treat that arm as unqualified. Retain the exception with the patch receipt, checkpoint identity, and prompt. Do not report a synthetic test or a worker configuration receipt as a live capture result.

## Run the matched timing

After qualification, start fresh engines sequentially with `capture_engine_kwargs(arm, weighted=weighted)`. Call `verify_capture_workers(engine, arm, weighted=weighted)` after startup and before timing. Each worker reports its installed patch hash and active configuration. The cache key includes the arm, reduction, decoder IDs and a digest of the patch and reducer. A raw graph cannot share the weighted graph's key.

Target-only and native MTP engines use their ordinary arguments. Supply neither capture fields nor capture engine arguments for those baselines. Apply the [serving comparison protocol](../../docs/superpowers/plans/2026-12-01-usage-weighted-streams.md#serving-comparison) for greedy target repeats, rollback, and paired timing. Live eager evidence does not establish numerical parity under compilation or CUDA graph replay. Report that distinction if using those modes.

## Reproduce the local tests

Set `GLM53_VLLM_SOURCE` to an unpacked [v0.34.0 source tree][tag]. From the project root, use a Python environment with PyTorch and pytest:

```sh
python -m pytest -o addopts= -q tests/test_weighted_vllm_{capture,upstream}.py
```

The tests execute the authenticated, patched target methods and the tagged DSpark projection path on small CPU tensors. A two-process Gloo test exercises sequence-parallel padding and gathering. These tests use stand-ins for attention and model weights.

Source paths at [the tag][tag]: [`Glm5NextModel` and the decoder][target], [mHC operators][mhc], [DSpark boundary resolution][boundaries], [the proposal's projection input][projection], [scheduler request phases][scheduler], and [compilation cache factors][cache].

[tag]: https://github.com/vllm-project/vllm/tree/v0.34.0
[target]: https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/vllm/models/glm5next/common/model.py
[mhc]: https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/vllm/model_executor/layers/mhc.py
[boundaries]: https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py
[projection]: https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py
[scheduler]: https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/vllm/v1/worker/gpu/model_runner.py
[cache]: https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/vllm/compilation/caching.py
