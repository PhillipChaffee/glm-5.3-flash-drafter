"""Per-checkpoint GLM capture configuration and driver API for isolated vLLM engines."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from glm_flash_drafter import usage_weighted_mean
from glm_flash_drafter.features import CANONICAL_ARMS, HC_MULT, HIDDEN_SIZE, NUM_DECODER_LAYERS
from gpu.modal_workers import weighted_vllm_patch
from gpu.modal_workers.weighted_vllm_patch import install_weighted_capture

if TYPE_CHECKING:
    from vllm import LLM
    from vllm.config import VllmConfig

DECODER_FIELD = "glm53_usage_weighted_decoders"
_GRAPH_KEY = "glm53_dspark_capture"
_WORKER_EXTENSION = "gpu.modal_workers.weighted_vllm_audit.CaptureAuditWorker"


def _arm_decoders(arm: str) -> tuple[int, ...]:
    if arm not in ("A", "G", "B"):
        message = f"Expected capture arm A, G, or B; got {arm!r}."
        raise ValueError(message)
    return CANONICAL_ARMS[arm].decoder_indices


def drafter_capture_fields(arm: str, *, weighted: bool) -> dict[str, list[int]]:
    """Return fields for the root of the exported DSpark config.json; raw omits the marker."""
    decoders = list(_arm_decoders(arm))
    fields = {"target_layer_ids": decoders}
    if weighted:
        fields[DECODER_FIELD] = decoders.copy()
    return fields


def _graph_identity(arm: str, *, weighted: bool) -> dict[str, Any]:
    # v0.34.0 hashes VllmConfig.additional_config, but ignores the checkpoint path in
    # SpeculativeConfig.compile_factors(). Bind capture semantics to the graph itself.
    digest = hashlib.sha256()
    for source in (weighted_vllm_patch.__file__, usage_weighted_mean.__file__):
        digest.update(Path(source).read_bytes())
    return {
        "arm": arm,
        "weighted": weighted,
        "decoders": list(_arm_decoders(arm)),
        "source_sha256": digest.hexdigest(),
    }


def capture_engine_kwargs(arm: str, *, weighted: bool, audit: bool = False) -> dict[str, Any]:
    """Return LLM kwargs for one matched arm. Audit engines run eagerly without prefix reuse."""
    options: dict[str, Any] = {
        "additional_config": {_GRAPH_KEY: _graph_identity(arm, weighted=weighted)},
        "worker_extension_cls": _WORKER_EXTENSION,
    }
    if audit:
        options.update(enforce_eager=True, enable_prefix_caching=False)
    return options


def _matches_decoders(value: object, decoders: tuple[int, ...]) -> bool:
    return (
        isinstance(value, list)
        and all(type(index) is int for index in value)
        and tuple(value) == decoders
    )


def _validate_flash_target(config: VllmConfig) -> None:
    target = config.model_config.hf_text_config
    shape = (target.model_type, target.num_hidden_layers, target.hc_mult, target.hidden_size)
    if shape != ("glm5_next_text", NUM_DECODER_LAYERS, HC_MULT, HIDDEN_SIZE) or not target.mhc:
        message = f"Expected the GLM-5.3-Flash mHC text target, got {shape}."
        raise ValueError(message)
    if config.parallel_config.pipeline_parallel_size != 1:
        message = "GLM capture requires a single pipeline stage."
        raise ValueError(message)


def resolve_target_capture(config: VllmConfig) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return expected vLLM boundaries and selected weighted decoder IDs for this target."""
    spec = config.speculative_config
    hf = spec.draft_model_config.hf_config if spec and spec.draft_model_config else None
    identity = config.additional_config.get(_GRAPH_KEY)
    weighted = hasattr(hf, DECODER_FIELD)
    if identity is None and not weighted:
        return (), ()
    if not isinstance(identity, dict) or spec is None or spec.method != "dspark":
        message = "A marked DSpark drafter requires matching capture_engine_kwargs."
        raise ValueError(message)
    arm = identity["arm"]
    decoders = _arm_decoders(arm)
    if identity != _graph_identity(arm, weighted=weighted):
        message = f"Arm {arm} capture graph identity disagrees with the drafter config."
        raise ValueError(message)
    if weighted and not _matches_decoders(getattr(hf, DECODER_FIELD), decoders):
        message = f"{DECODER_FIELD} must be the ordered zero-indexed decoders {decoders}."
        raise ValueError(message)
    # Check DSpark's own IDs as well as the effective boundary IDs. An explicit Eagle
    # override takes precedence over DSpark's +1 in the upstream resolver.
    if not _matches_decoders(getattr(hf, "target_layer_ids", None), decoders):
        message = f"DSpark target_layer_ids must match arm {arm}: {decoders}."
        raise ValueError(message)
    _validate_flash_target(config)
    if not spec.uses_aux_hidden_states:
        message = "DSpark must consume auxiliary states."
        raise ValueError(message)
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (  # noqa: PLC0415
        get_eagle3_aux_layers_from_config,
    )

    boundaries = tuple(i + 1 for i in decoders)
    if get_eagle3_aux_layers_from_config(spec) != boundaries:
        message = f"Effective vLLM aux boundaries must equal {boundaries} for arm {arm}."
        raise ValueError(message)
    return boundaries, decoders if weighted else ()


def verify_capture_workers(
    engine: LLM, arm: str, *, weighted: bool, tensor_parallel_size: int = 4
) -> list[dict[str, Any]]:
    """Require every TP rank to report the requested target boundaries and reduction."""
    decoders = _arm_decoders(arm)
    if tensor_parallel_size < 1:
        message = "Expected at least one tensor-parallel worker."
        raise ValueError(message)
    statuses: list[dict[str, Any]] = engine.collective_rpc("glm53_capture_status")
    if {row["rank"] for row in statuses} != set(range(tensor_parallel_size)) or len(
        statuses
    ) != tensor_parallel_size:
        message = "Did not observe the expected tensor-parallel workers."
        raise RuntimeError(message)
    for row in statuses:
        if (
            row["boundaries"] != [index + 1 for index in decoders]
            or row["weighted_decoders"] != (list(decoders) if weighted else [])
            or row["patched_sha256"] != weighted_vllm_patch.PATCHED_SHA256
        ):
            message = f"Wrong active target capture for arm {arm}: {row}."
            raise RuntimeError(message)
    return statuses


def _matches_request(
    row: dict[str, Any], external_id: str, prompt: list[int], decoders: tuple[int, ...]
) -> bool:
    # v0.34.0 normally appends an eight-hex-digit suffix to the external request ID.
    if not re.fullmatch(re.escape(external_id) + r"(?:-[0-9a-f]{8})?", row["request_id"]):
        return False
    phases = row["phases"]
    if phases.keys() != {"prefill", "decode"}:
        return False
    for phase in phases.values():
        if tuple(slot["decoder"] for slot in phase["slots"]) != decoders:
            return False
        if not phase["target_norm_input_equals_raw"] or not phase["positions"]:
            return False
    prefill = phases["prefill"]
    decode = phases["decode"]
    ids = prefill["input_token_ids"]
    return (
        bool(ids)
        and prefill["positions"] == list(range(len(ids)))
        and ids == prompt[: len(ids)]
        and decode["prefill_length"] == len(prompt)
        and decode["num_computed_prefill_tokens"] >= len(prompt)
        and decode["positions"][0] >= len(prompt)
        and decode["scheduled_draft_tokens"] > 0
    )


def audit_capture(
    engine: LLM,
    arm: str,
    prompt_token_ids: list[int],
    *,
    weighted: bool,
    tensor_parallel_size: int = 4,
) -> dict[str, Any]:
    """Run one real greedy request and return JSON evidence from every rank's DSpark projection.

    Use a fresh, idle engine with ``capture_engine_kwargs(..., audit=True)``. Pass
    2-128 saved prompt tokens. Missing prefill or decode evidence raises an error.
    """
    from vllm import SamplingParams  # noqa: PLC0415

    if not 2 <= len(prompt_token_ids) <= 128:  # noqa: PLR2004 - bound eager audit memory
        message = "The audit requires 2-128 prompt tokens."
        raise ValueError(message)
    statuses = verify_capture_workers(
        engine, arm, weighted=weighted, tensor_parallel_size=tensor_parallel_size
    )
    try:
        engine.collective_rpc("glm53_begin_capture_audit")
        (output,) = engine.generate(
            [{"prompt_token_ids": prompt_token_ids}],
            SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=20),
            use_tqdm=False,
        )
        rows: list[dict[str, Any]] = engine.collective_rpc("glm53_capture_evidence")
    finally:
        engine.collective_rpc("glm53_end_capture_audit")
    if (
        len(rows) != len(statuses)
        or {row["rank"] for row in rows} != {s["rank"] for s in statuses}
        or len({row["request_id"] for row in rows}) != 1
        or any(
            not _matches_request(row, output.request_id, prompt_token_ids, _arm_decoders(arm))
            for row in rows
        )
    ):
        message = "Capture evidence does not cover every worker and the generated request."
        raise RuntimeError(message)
    return {
        "arm": arm,
        "weighted": weighted,
        "mode": "live_eager_projection",
        "graph_identity": _graph_identity(arm, weighted=weighted),
        "request_id": output.request_id,
        "prompt_token_ids": prompt_token_ids,
        "generated_token_ids": list(output.outputs[0].token_ids),
        "workers": rows,
    }


__all__ = [
    "DECODER_FIELD",
    "audit_capture",
    "capture_engine_kwargs",
    "drafter_capture_fields",
    "install_weighted_capture",
    "resolve_target_capture",
    "verify_capture_workers",
]
