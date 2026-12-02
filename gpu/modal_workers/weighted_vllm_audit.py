"""Observe selected GLM decoder outputs and the live DSpark projection on each TP worker."""

from __future__ import annotations

import hashlib
import inspect
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from glm_flash_drafter.features import HC_MULT, NUM_DECODER_LAYERS
from glm_flash_drafter.usage_weighted_mean import USAGE_SHARES, reduce_completed_streams
from gpu.modal_workers.weighted_vllm_patch import MODEL_MODULE, PATCHED_SHA256

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor
    from vllm.models.glm5next.common.model import Glm5NextDecoderLayer, Glm5NextModel
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

_FINAL = NUM_DECODER_LAYERS - 1


def _checked_error(actual: Tensor, reference: Tensor, absolute_terms: Tensor) -> float:
    import torch  # noqa: PLC0415

    error = (actual.double() - reference).abs()
    # Half a feature-dtype ULP for the final cast, plus FP32 product/add roundoff
    # on the original terms (relative error on the sum alone fails at cancellation).
    dtype = torch.finfo(actual.dtype)
    bound = 0.5 * dtype.eps * (reference.abs() + dtype.tiny)
    bound += (2 * HC_MULT) * torch.finfo(torch.float32).eps * absolute_terms
    if not (torch.isfinite(error) & (error <= bound)).all().item():
        message = f"Live feature exceeds roundoff bound; max absolute error {error.max().item()}."
        raise RuntimeError(message)
    return float(error.max().item())


def _compare_projection_slot(
    actual: Tensor, streams: Tensor, decoder: int, raw: Tensor, *, weighted: bool
) -> dict[str, Any]:
    if actual.shape != raw.shape or actual.dtype != streams.dtype:
        message = "DSpark projection slot and completed target streams disagree on shape or dtype."
        raise RuntimeError(message)
    values = streams.double()
    shares = USAGE_SHARES[decoder]
    terms = (values * values.new_tensor(shares).view(1, HC_MULT, 1)) / sum(shares)
    weighted_ref = terms.sum(1)
    raw_ref = values.mean(1)
    raw_scale = values.abs().mean(1)
    uniform = reduce_completed_streams(streams, (0.25, 0.25, 0.25, 0.25))
    if not uniform.equal(raw):
        message = f"Uniform coefficients did not reproduce the native mean at decoder {decoder}."
        raise RuntimeError(message)
    return {
        "decoder": decoder,
        "rows": actual.shape[0],
        "shares": list(shares),
        "feature_dtype": str(actual.dtype),
        "projection_max_abs_error": _checked_error(
            actual,
            weighted_ref if weighted else raw_ref,
            terms.abs().sum(1) if weighted else raw_scale,
        ),
        "vendor_raw_max_abs_error": _checked_error(raw, raw_ref, raw_scale),
        "uniform_max_abs_error": _checked_error(uniform, raw_ref, raw_scale),
        "uniform_equals_vendor_raw": True,
        "projection_minus_raw_max_abs": float((actual.float() - raw.float()).abs().max().item()),
        "weighted_reference_minus_raw_max_abs": float(
            (weighted_ref - raw.double()).abs().max().item()
        ),
    }


class ProjectionAudit:
    """Hold one eager target step's independent stream observations until DSpark consumes it."""

    def __init__(
        self,
        target: Glm5NextModel,
        speculator: DSparkSpeculator,
        gather: Callable[[Tensor], Tensor],
        contract: Callable[[Tensor, int], Tensor],
    ) -> None:
        """Use the live target and speculator that share a worker."""
        self.target = target
        self.speculator = speculator
        self.gather = gather
        self.contract = contract
        self.decoders = tuple(int(i) - 1 for i in target.glm53_aux_boundaries)
        self.weighted = bool(target.glm53_weighted_decoders)
        self.streams: dict[int, Tensor] = {}
        self.norm_input: Tensor | None = None
        self.request_id: str | None = None
        self.phases: dict[str, dict[str, Any]] = {}
        self.hooks = ExitStack()

    def _remember_streams(self, decoder: int, completed: Tensor) -> None:
        if decoder in self.streams or completed.ndim != 3 or completed.shape[1] != HC_MULT:  # noqa: PLR2004
            message = f"Missing, duplicated or malformed completed streams at decoder {decoder}."
            raise RuntimeError(message)
        self.streams[decoder] = completed.detach().clone()

    def _decoder_output(
        self, layer: Glm5NextDecoderLayer, _args: object, state: tuple[Tensor, ...]
    ) -> None:
        # Evaluate the observed decoder's deferred post independently of the aux tap.
        self._remember_streams(layer.layer_idx, layer.hc_post(*state))

    def _final_post(self, _op: object, _args: object, completed: Tensor) -> None:
        self._remember_streams(_FINAL, completed)

    def _norm_input(self, _norm: object, args: tuple[Tensor, ...]) -> None:
        self.norm_input = args[0].detach().clone()

    def install(self) -> None:
        """Attach hooks only after warmup, and pair each projection with its real InputBatch."""
        for decoder in self.decoders:
            layer = self.target.layers[decoder]
            if layer.layer_idx != decoder:
                message = f"Target layer index does not match requested decoder {decoder}."
                raise RuntimeError(message)
            if decoder != _FINAL:
                self.hooks.enter_context(layer.register_forward_hook(self._decoder_output))
        last = self.target.layers[_FINAL]
        self.hooks.enter_context(last.mhc_post_op.register_forward_hook(self._final_post))
        self.hooks.enter_context(self.target.norm.register_forward_pre_hook(self._norm_input))
        propose = self.speculator.propose
        if "propose" in vars(self.speculator):
            message = "Expected the unmodified DSpark proposal method."
            raise RuntimeError(message)
        self.speculator.propose = partial(
            self._observe_proposal, propose, inspect.signature(propose)
        )
        self.hooks.callback(delattr, self.speculator, "propose")

    def _observe_proposal(
        self,
        propose: Callable[..., Tensor],
        signature: inspect.Signature,
        *args: object,
        **kwargs: object,
    ) -> Tensor:
        params = signature.bind(*args, **kwargs).arguments
        try:
            if params.get("dummy_run") or params.get("is_profile"):
                return propose(*args, **kwargs)
            batch = params["input_batch"]
            if batch.num_reqs != 1 or batch.pcp is not None:
                message = "Audit one request at a time without prefill context parallelism."
                raise RuntimeError(message)
            (request_id,) = batch.req_ids
            if self.request_id not in (None, request_id):
                message = "The audit observed multiple request IDs."
                raise RuntimeError(message)
            self.request_id = request_id
            phase = "prefill" if bool(batch.is_prefilling_np[0]) else "decode"
            if phase in self.phases or (phase == "decode" and not batch.num_draft_tokens):
                return propose(*args, **kwargs)
            hook = partial(self._observe_projection, batch, phase)
            with self.speculator.model.model.fc.register_forward_pre_hook(hook):
                result = propose(*args, **kwargs)
            if phase not in self.phases:
                message = f"Did not observe a live DSpark {phase} projection."
                raise RuntimeError(message)
            return result
        finally:
            self.streams.clear()
            self.norm_input = None

    def _real_streams(self, decoder: int, rows: int) -> Tensor:
        streams = self.streams[decoder]
        if self.target.is_sequence_parallel:
            width = streams.shape[-1]
            streams = self.gather(streams.flatten(1)).reshape(-1, HC_MULT, width)
        return streams[:rows]

    def _observe_projection(
        self, batch: InputBatch, phase: str, _fc: object, args: tuple[Tensor, ...]
    ) -> None:
        (projection,) = args
        rows = batch.num_tokens
        if self.norm_input is None or rows < 1 or phase in self.phases:
            message = "Expected one real DSpark context projection and target final norm input."
            raise RuntimeError(message)
        if projection.shape != (rows, len(self.decoders) * self.target.config.hidden_size):
            message = "DSpark projection does not contain exactly the requested full token rows."
            raise RuntimeError(message)
        slots = projection.split(self.target.config.hidden_size, dim=-1)
        metrics = []
        for decoder, slot in zip(self.decoders, slots, strict=True):
            streams = self._real_streams(decoder, rows)
            raw = self.contract(streams, HC_MULT)
            try:
                metrics.append(
                    _compare_projection_slot(slot, streams, decoder, raw, weighted=self.weighted)
                )
            except RuntimeError as exc:
                message = f"{phase} decoder {decoder}: {exc}"
                raise RuntimeError(message) from exc
        final_raw = self.contract(self._real_streams(_FINAL, rows), HC_MULT)
        if not self.norm_input[:rows].equal(final_raw):
            message = "Target final RMSNorm did not consume the unweighted final mean."
            raise RuntimeError(message)
        self.phases[phase] = {
            "positions": batch.positions[:rows].tolist(),
            "input_token_ids": batch.input_ids[:rows].tolist(),
            "num_computed_prefill_tokens": int(batch.num_computed_prefill_tokens_np[0]),
            "prefill_length": int(batch.prefill_len_np[0]),
            "scheduled_draft_tokens": int(batch.num_draft_tokens),
            "device": str(projection.device),
            "target_norm_input_equals_raw": True,
            "slots": metrics,
        }

    def evidence(self) -> dict[str, Any]:
        """Require both real phases and distinguish each weighted slot from its raw control."""
        if self.phases.keys() != {"prefill", "decode"}:
            message = f"Missing live prefill or decode evidence; observed {list(self.phases)}."
            raise RuntimeError(message)
        for phase, record in self.phases.items():
            for slot in record["slots"]:
                delta = slot["projection_minus_raw_max_abs"]
                if (self.weighted and delta == 0) or (not self.weighted and delta != 0):
                    message = (
                        f"Cannot verify requested reduction at {phase} decoder {slot['decoder']}."
                    )
                    raise RuntimeError(message)
        return {"request_id": self.request_id, "phases": self.phases}


class CaptureAuditWorker:
    """Named vLLM worker RPCs. The driver transfers measurements, never hidden states."""

    model_runner: GPUModelRunner
    rank: int
    _glm53_audit: ProjectionAudit | None = None

    def glm53_capture_status(self) -> dict[str, Any]:
        """Return the actually loaded target's boundaries and weighting on this worker."""
        target = self.model_runner.get_model().get_language_model().model
        source = sys.modules.get(MODEL_MODULE)
        if (
            source is None
            or source.__file__ is None
            or not isinstance(target, source.Glm5NextModel)
        ):
            message = "The worker did not load the tagged GLM target module."
            raise RuntimeError(message)
        digest = hashlib.sha256(Path(source.__file__).read_bytes()).hexdigest()
        if digest != PATCHED_SHA256:
            message = f"Worker GLM patch SHA-256 mismatch: {digest}."
            raise RuntimeError(message)
        if target.aux_hidden_state_layers != target.glm53_aux_boundaries:
            message = "Active target aux boundaries do not match the capture configuration."
            raise RuntimeError(message)
        return {
            "rank": self.rank,
            "patched_sha256": digest,
            "boundaries": list(target.aux_hidden_state_layers),
            "weighted_decoders": list(target.glm53_weighted_decoders),
        }

    def glm53_begin_capture_audit(self) -> None:
        """Start observing the next request on a dedicated eager DSpark engine."""
        from vllm.distributed import tensor_model_parallel_all_gather  # noqa: PLC0415
        from vllm.model_executor.layers.mhc import hc_contract  # noqa: PLC0415
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (  # noqa: PLC0415
            DSparkSpeculator,
        )

        runner = self.model_runner
        if (
            self._glm53_audit is not None
            or not runner.model_config.enforce_eager
            or runner.cache_config.enable_prefix_caching
            or runner.load_config.load_format == "dummy"
            or not isinstance(runner.speculator, DSparkSpeculator)
        ):
            message = (
                "Expected eager DSpark with real weights, no prefix cache and no active audit."
            )
            raise RuntimeError(message)
        audit = ProjectionAudit(
            runner.get_model().get_language_model().model,
            runner.speculator,
            partial(tensor_model_parallel_all_gather, dim=0),
            hc_contract,
        )
        try:
            audit.install()
        except BaseException:
            audit.hooks.close()
            raise
        self._glm53_audit = audit

    def glm53_capture_evidence(self) -> dict[str, Any]:
        """Return this worker's completed real-request evidence or fail closed."""
        if self._glm53_audit is None:
            message = "Capture audit is not active."
            raise RuntimeError(message)
        return self.glm53_capture_status() | self._glm53_audit.evidence()

    def glm53_end_capture_audit(self) -> None:
        """Release the temporary proposal wrapper, module hooks, and reference tensors."""
        if self._glm53_audit is not None:
            self._glm53_audit.hooks.close()
            self._glm53_audit = None
