"""Install the experiment's source edit in the container's vLLM v0.34.0 wheel."""

from __future__ import annotations

import hashlib
import sys
from importlib import invalidate_caches, metadata, util
from pathlib import Path
from tempfile import NamedTemporaryFile

MODEL_MODULE = "vllm.models.glm5next.common.model"
MODEL_FILE = "vllm/models/glm5next/common/model.py"
VENDOR_SHA256 = "8c199d7ef5e4034b968c667ca4f52af0d777db5079a236b8c112d4beaa6d088f"
PATCHED_SHA256 = "cd7aa5c4329f3c3e8641d6264ae0031e2a35d4e6dd03dc5868e0999b6d5eb923"

# Anchors from vllm-project/vllm v0.34.0 (Apache-2.0). Both the original and the
# installed file must authenticate; a previously installed, different edit is not reusable.
_EDITS = (
    (
        "logger = init_logger(__name__)",
        """from glm_flash_drafter.usage_weighted_mean import usage_weighted_mean
from gpu.modal_workers.weighted_vllm_capture import resolve_target_capture

logger = init_logger(__name__)""",
    ),
    (
        "        comb: torch.Tensor | None = None,\n    ) -> tuple[",
        """        comb: torch.Tensor | None = None,
        final_weighted_aux: list[torch.Tensor] | None = None,
    ) -> tuple[""",
    ),
    (
        "            x = hc_contract(x, self.n)",
        """            if final_weighted_aux is not None:
                final_weighted_aux.append(usage_weighted_mean(x, self.layer_idx))
            x = hc_contract(x, self.n)""",
    ),
    (
        "        self._aux_post_op = MHCPostOp()",
        """        self._aux_post_op = MHCPostOp()
        self.glm53_aux_boundaries, self.glm53_weighted_decoders = resolve_target_capture(
            vllm_config
        )""",
    ),
    (
        "        if post is None:\n            return hidden_states",
        """        if post is None:
            if decoder_index in self.glm53_weighted_decoders:
                raise RuntimeError("Missing deferred mHC state for weighted capture")
            return hidden_states""",
    ),
    (
        '        comb: torch.Tensor | None,\n    ) -> torch.Tensor:\n        """Completed',
        '''        comb: torch.Tensor | None,
        decoder_index: int | None = None,
    ) -> torch.Tensor:
        """Completed''',
    ),
    (
        "        return hc_contract(completed, self.config.hc_mult)",
        """        if decoder_index in self.glm53_weighted_decoders:
            return usage_weighted_mean(completed, decoder_index)
        return hc_contract(completed, self.config.hc_mult)""",
    ),
    (
        "        aux_hidden_states: list[torch.Tensor] = []",
        """        if (self.glm53_aux_boundaries
                and self.aux_hidden_state_layers != self.glm53_aux_boundaries):
            raise RuntimeError("Active vLLM aux boundaries differ from DSpark capture contract")
        final_weighted_aux = [] if self.end_layer - 1 in self.glm53_weighted_decoders else None
        aux_hidden_states: list[torch.Tensor] = []""",
    ),
    (
        "                    hidden_states, residual, post, comb\n                )",
        "                    hidden_states, residual, post, comb, idx - 1\n                )",
    ),
    (
        "                positions, hidden_states, residual, post, comb\n            )",
        """                positions, hidden_states, residual, post, comb, final_weighted_aux
            )""",
    ),
    (
        "            final_aux = self._aux_hidden_state(hidden_states, residual, post, comb)",
        """            if final_weighted_aux is None:
                final_aux = self._aux_hidden_state(hidden_states, residual, post, comb)
            else:
                (final_aux,) = final_weighted_aux""",
    ),
    (
        "        hidden_states = self.norm(hidden_states)",
        """        if (self.glm53_aux_boundaries
                and len(aux_hidden_states) != len(self.glm53_aux_boundaries)):
            raise RuntimeError("GLM target did not emit every selected DSpark feature")
        hidden_states = self.norm(hidden_states)""",
    ),
)


def _sha256(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def patched_model_source(source: bytes) -> bytes:
    """Return the patched source only for the pristine tag or this exact installed edit."""
    digest = _sha256(source)
    if digest == PATCHED_SHA256:
        return source
    if digest != VENDOR_SHA256:
        message = "Unrecognized vLLM model source SHA-256."
        raise ValueError(message)
    text = source.decode()
    for before, after in _EDITS:
        text = text.replace(before, after)
    patched = text.encode()
    if _sha256(patched) != PATCHED_SHA256:
        message = "The edit does not produce the validated vLLM model SHA-256."
        raise RuntimeError(message)
    return patched


def install_weighted_capture() -> dict[str, str]:
    """Atomically patch the isolated wheel before any process imports the GLM model.

    Call once before constructing any engine. Spawned workers import the same file.
    A repeated call accepts only the byte-identical installed patch.
    """
    dist = metadata.distribution("vllm")
    if dist.version.partition("+")[0] != "0.34.0":
        message = f"Expected vLLM 0.34.0, found {dist.version}."
        raise ValueError(message)
    path = Path(str(dist.locate_file(MODEL_FILE))).resolve(strict=True)
    spec = util.find_spec("vllm")
    if spec is None or not spec.origin or Path(spec.origin).resolve().parent != path.parents[3]:
        message = "The imported vLLM package does not match the installed wheel."
        raise RuntimeError(message)
    original = path.read_bytes()
    patched = patched_model_source(original)
    loaded = sys.modules.get(MODEL_MODULE)
    if loaded is not None and (
        patched != original or not hasattr(loaded, "resolve_target_capture")
    ):
        message = "Install weighted capture before importing the vLLM GLM target."
        raise RuntimeError(message)
    if patched != original:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            tmp = Path(handle.name)
            try:
                handle.write(patched)
                handle.flush()
                tmp.chmod(path.stat().st_mode)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        invalidate_caches()
    return {
        "vllm": dist.version,
        "vendor_sha256": VENDOR_SHA256,
        "patched_sha256": _sha256(patched),
    }
