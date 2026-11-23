"""5-layer GLM-5.3-Flash DSpark drafter configuration, parameter accounting, and window mask."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from glm_flash_drafter.features import HIDDEN_SIZE, VOCAB_SIZE, FeatureSet

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from types import ModuleType

    import torch
    from torch import nn

type PreFcSlotNorm = Literal["none", "per_slot_rms"]

DEFAULT_NUM_LAYERS = 5
DEFAULT_INTERMEDIATE_SIZE = 12_288
DEFAULT_NUM_ATTENTION_HEADS = 64
DEFAULT_NUM_KEY_VALUE_HEADS = 64
DEFAULT_HEAD_DIM = 64
DEFAULT_ROPE_THETA = 10_000.0
DEFAULT_BLOCK_SIZE = 8
DEFAULT_MASK_TOKEN_ID = 154_856
DEFAULT_CONTEXT_WINDOW = 2048
DEFAULT_MARKOV_RANK = 256
DEFAULT_RMS_NORM_EPS = 1e-5
DEFAULT_TEACHER_RMS_NORM_EPS = 1e-5
_INIT_STD = 0.02
_REQUIRED_FROZEN_TENSOR_KEYS = frozenset({"embed_tokens", "lm_head", "teacher_norm"})


def _require_positive_int(value: int, name: str) -> None:
    if value <= 0:
        message = f"{name} must be positive, got {value}."
        raise ValueError(message)


def _require_non_negative_int(value: int, name: str) -> None:
    if value < 0:
        message = f"{name} must be non-negative, got {value}."
        raise ValueError(message)


def _require_positive_float(value: float, name: str) -> None:
    if value <= 0.0:
        message = f"{name} must be positive, got {value}."
        raise ValueError(message)


@dataclass(frozen=True)
class GlmDrafterConfig:
    """Architecture and conditioning configuration for the 5-layer GLM-5.3-Flash DSpark drafter.

    Defaults match the Issue #3 approved dense single-stream RoPE baseline.

    Attributes:
        feature_set: Ordered context-feature slots projected into the draft backbone.
        num_layers: Number of dense transformer decoder layers in the draft backbone.
        hidden_size: Model hidden width shared by target features and draft layers.
        intermediate_size: Gated SiLU MLP intermediate width in each draft layer.
        num_attention_heads: Number of query attention heads per draft layer.
        num_key_value_heads: Number of key/value attention heads per draft layer.
        head_dim: Per-head attention dimension.
        vocab_size: Full target vocabulary size.
        rope_theta: Base frequency for full-head RoPE.
        block_size: Number of synthetic draft rows (anchor plus mask tokens).
        mask_token_id: Internal synthetic mask embedding row identifier.
        context_window: Anchor-relative same-document target-feature window (`a - W <= t < a`).
        markov_rank: Rank of the vanilla sequential Markov logit correction head (`0` disables it).
        pre_fc_slot_norm: Optional per-slot RMSNorm applied before context projection (`fc`).
        rms_norm_eps: Numerical stabilization epsilon for draft RMSNorm modules.
        teacher_rms_norm_eps: Epsilon for frozen target `teacher_norm` matching
            `reference/glm-5.3-flash/config.json` (`text_config.rms_norm_eps = 1e-5`).
    """

    feature_set: FeatureSet
    num_layers: int = DEFAULT_NUM_LAYERS
    hidden_size: int = HIDDEN_SIZE
    intermediate_size: int = DEFAULT_INTERMEDIATE_SIZE
    num_attention_heads: int = DEFAULT_NUM_ATTENTION_HEADS
    num_key_value_heads: int = DEFAULT_NUM_KEY_VALUE_HEADS
    head_dim: int = DEFAULT_HEAD_DIM
    vocab_size: int = VOCAB_SIZE
    rope_theta: float = DEFAULT_ROPE_THETA
    block_size: int = DEFAULT_BLOCK_SIZE
    mask_token_id: int = DEFAULT_MASK_TOKEN_ID
    context_window: int = DEFAULT_CONTEXT_WINDOW
    markov_rank: int = DEFAULT_MARKOV_RANK
    pre_fc_slot_norm: PreFcSlotNorm = "none"
    rms_norm_eps: float = DEFAULT_RMS_NORM_EPS
    teacher_rms_norm_eps: float = DEFAULT_TEACHER_RMS_NORM_EPS

    def __post_init__(self) -> None:
        """Validate dimensions, head divisibility, and token bounds."""
        _require_positive_int(self.num_layers, "num_layers")
        _require_positive_int(self.hidden_size, "hidden_size")
        _require_positive_int(self.intermediate_size, "intermediate_size")
        _require_positive_int(self.num_attention_heads, "num_attention_heads")
        _require_positive_int(self.num_key_value_heads, "num_key_value_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            message = (
                "num_attention_heads must be divisible by num_key_value_heads, "
                f"got {self.num_attention_heads} and {self.num_key_value_heads}."
            )
            raise ValueError(message)
        _require_positive_int(self.head_dim, "head_dim")
        _require_positive_int(self.vocab_size, "vocab_size")
        _require_positive_float(self.rope_theta, "rope_theta")
        _require_positive_int(self.block_size, "block_size")
        if not 0 <= self.mask_token_id < self.vocab_size:
            message = (
                f"mask_token_id must be in [0, {self.vocab_size - 1}], got {self.mask_token_id}."
            )
            raise ValueError(message)
        _require_non_negative_int(self.context_window, "context_window")
        _require_non_negative_int(self.markov_rank, "markov_rank")
        _require_positive_float(self.rms_norm_eps, "rms_norm_eps")
        _require_positive_float(self.teacher_rms_norm_eps, "teacher_rms_norm_eps")


@dataclass(frozen=True)
class ParameterCounts:
    """Exact frozen and trainable parameter breakdown for a configured drafter.

    Attributes:
        frozen: Parameters copied from the target model (`embed_tokens`, `lm_head`, `teacher_norm`).
        trainable: Total trainable drafter parameters.
        fc_params: Parameters in the bias-free context projection (`fc`).
        pre_fc_norm_params: Parameters in optional per-slot pre-`fc` RMSNorm modules.
        backbone_params: Parameters across `hidden_norm`, all draft layers, and final `norm`.
        markov_params: Parameters in the vanilla low-rank Markov head (`markov_w1`, `markov_w2`).
        confidence_params: Parameters in the biased confidence linear head.
    """

    frozen: int
    trainable: int
    fc_params: int
    pre_fc_norm_params: int
    backbone_params: int
    markov_params: int
    confidence_params: int

    @property
    def total(self) -> int:
        """Return total parameters (frozen plus trainable)."""
        return self.frozen + self.trainable


def count_drafter_parameters(config: GlmDrafterConfig) -> ParameterCounts:
    """Compute exact frozen and trainable parameter counts from a drafter config.

    Derives every component count from `config` dimensions: frozen target embeddings,
    output head, and teacher final RMSNorm; bias-free context projection and optional
    per-slot RMSNorm; 5 dense Qwen3-style RoPE layers with Q/K RMSNorm and gated SiLU MLP;
    vanilla rank-`R` Markov head; and biased `(hidden_size + markov_rank) -> 1` confidence head.

    Args:
        config: Drafter architecture and feature-set configuration.

    Returns:
        Exact parameter count breakdown for the configured drafter.
    """
    hidden = config.hidden_size
    vocab = config.vocab_size
    width_units = config.feature_set.total_width_units

    frozen = 2 * vocab * hidden + hidden
    fc_params = width_units * hidden * hidden
    pre_fc_norm_params = width_units * hidden if config.pre_fc_slot_norm == "per_slot_rms" else 0

    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    per_layer_attn = hidden * q_dim + 2 * hidden * kv_dim + q_dim * hidden + 2 * config.head_dim
    per_layer_mlp = 3 * hidden * config.intermediate_size
    per_layer_norms = 2 * hidden
    backbone_params = (
        hidden + config.num_layers * (per_layer_attn + per_layer_mlp + per_layer_norms) + hidden
    )

    markov_params = 2 * vocab * config.markov_rank if config.markov_rank > 0 else 0
    confidence_params = (hidden + config.markov_rank) + 1
    trainable = fc_params + pre_fc_norm_params + backbone_params + markov_params + confidence_params
    return ParameterCounts(
        frozen=frozen,
        trainable=trainable,
        fc_params=fc_params,
        pre_fc_norm_params=pre_fc_norm_params,
        backbone_params=backbone_params,
        markov_params=markov_params,
        confidence_params=confidence_params,
    )


def build_document_window_mask(
    anchor_position: int,
    context_doc_ids: Sequence[int],
    anchor_doc_id: int,
    block_size: int = DEFAULT_BLOCK_SIZE,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
) -> tuple[tuple[bool, ...], ...]:
    """Build the anchor-relative same-document attention mask for one draft block.

    Every synthetic row in the draft block shares the same context visibility: a context
    position `t` is visible iff `context_doc_ids[t] == anchor_doc_id` and
    `anchor_position - context_window <= t < anchor_position`. All `block_size` trailing
    draft-block positions attend to one another bidirectionally.

    Args:
        anchor_position: Sequence index `a` of the anchor token.
        context_doc_ids: Document identifier for each context position `t`.
        anchor_doc_id: Document identifier of the anchor token's document.
        block_size: Number of synthetic draft rows in the block.
        context_window: Maximum backward context span `W` from the anchor.

    Returns:
        Tuple of `block_size` boolean rows, each of length `len(context_doc_ids) + block_size`.
    """
    _require_non_negative_int(anchor_position, "anchor_position")
    _require_positive_int(block_size, "block_size")
    _require_non_negative_int(context_window, "context_window")

    window_start = anchor_position - context_window
    context_row = tuple(
        doc_id == anchor_doc_id and window_start <= position < anchor_position
        for position, doc_id in enumerate(context_doc_ids)
    )
    full_row = context_row + (True,) * block_size
    return (full_row,) * block_size


def _import_torch() -> ModuleType:
    try:
        return importlib.import_module("torch")
    except ModuleNotFoundError as exc:
        message = (
            "PyTorch is required to construct the GLM-5.3-Flash DSpark drafter module. "
            "Install the optional `gpu` dependencies to use build_glm_dspark_drafter."
        )
        raise RuntimeError(message) from exc


def _rotate_half(torch_mod: ModuleType, tensor: torch.Tensor) -> torch.Tensor:  # pragma: no cover
    half = tensor.shape[-1] // 2
    rotated: torch.Tensor = torch_mod.cat((-tensor[..., half:], tensor[..., :half]), dim=-1)
    return rotated


def _apply_rope(
    torch_mod: ModuleType,
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:  # pragma: no cover
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (_rotate_half(torch_mod, q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (_rotate_half(torch_mod, k) * sin)
    return q_embed, k_embed


def _init_module_weights(torch_mod: ModuleType, module: nn.Module) -> None:  # pragma: no cover
    nn_mod = torch_mod.nn
    for submodule in module.modules():
        if isinstance(submodule, nn_mod.Linear):
            nn_mod.init.normal_(submodule.weight, mean=0.0, std=_INIT_STD)
            if submodule.bias is not None:
                nn_mod.init.zeros_(submodule.bias)
        elif isinstance(submodule, nn_mod.Embedding):
            nn_mod.init.normal_(submodule.weight, mean=0.0, std=_INIT_STD)
        elif isinstance(submodule, nn_mod.RMSNorm):
            nn_mod.init.ones_(submodule.weight)


def _copy_and_freeze_target_tensors(
    torch_mod: ModuleType,
    embed_tokens: nn.Embedding,
    lm_head: nn.Linear,
    teacher_norm: nn.RMSNorm,
    frozen_tensors: Mapping[str, torch.Tensor],
) -> None:
    provided_keys = frozenset(frozen_tensors.keys())
    missing_keys = sorted(_REQUIRED_FROZEN_TENSOR_KEYS - provided_keys)
    if missing_keys:
        message = f"frozen_tensors is missing required key(s): {missing_keys}."
        raise ValueError(message)
    unknown_keys = sorted(provided_keys - _REQUIRED_FROZEN_TENSOR_KEYS)
    if unknown_keys:
        message = f"frozen_tensors contains unknown key(s): {unknown_keys}."
        raise ValueError(message)

    targets: tuple[tuple[str, nn.Module, torch.Tensor], ...] = (
        ("embed_tokens", embed_tokens, embed_tokens.weight),
        ("lm_head", lm_head, lm_head.weight),
        ("teacher_norm", teacher_norm, teacher_norm.weight),
    )
    for name, _, target_weight in targets:
        source = frozen_tensors[name]
        if tuple(source.shape) != tuple(target_weight.shape):
            message = (
                f"frozen_tensors[{name!r}] shape {tuple(source.shape)} does not match "
                f"expected weight shape {tuple(target_weight.shape)}."
            )
            raise ValueError(message)

    with torch_mod.no_grad():
        for name, _, target_weight in targets:
            target_weight.copy_(frozen_tensors[name].detach())

    for _, frozen_module, _ in targets:
        for param in frozen_module.parameters():
            param.requires_grad = False


def build_glm_dspark_drafter(
    config: GlmDrafterConfig,
    frozen_tensors: Mapping[str, torch.Tensor],
) -> nn.Module:
    """Lazily construct the PyTorch 5-layer GLM-5.3-Flash DSpark drafter module.

    Imports PyTorch only when called so pure-Python configuration, parameter counting,
    and mask construction remain usable in CPU-only environments without PyTorch.
    Initializes all trainable modules fresh (`N(0, 0.02)` weights, zero biases, unit
    RMSNorm scales) and then copies and freezes `embed_tokens`, `lm_head`, and the
    separate `teacher_norm` applied once to raw `M45`.

    Args:
        config: Drafter architecture and feature-set configuration.
        frozen_tensors: Mapping containing `"embed_tokens"`, `"lm_head"`, and
            `"teacher_norm"` tensors copied from the frozen target model.

    Returns:
        An initialized `torch.nn.Module` implementing the 5-layer dense RoPE drafter,
        optional pre-`fc` per-slot RMSNorm, vanilla Markov head, confidence head, and
        `compute_teacher_logits(raw_m45)`.
    """
    torch_mod = _import_torch()
    return _build_torch_drafter(torch_mod, config, frozen_tensors)  # pragma: no cover


def _build_torch_drafter(
    torch_mod: ModuleType,
    config: GlmDrafterConfig,
    frozen_tensors: Mapping[str, torch.Tensor],
) -> nn.Module:  # pragma: no cover
    nn_mod = torch_mod.nn
    functional = torch_mod.nn.functional
    module_base: type[nn.Module] = nn_mod.Module

    class _RotaryEmbedding(module_base):  # type: ignore[valid-type,misc]
        def __init__(self, head_dim: int, theta: float) -> None:
            super().__init__()
            self.head_dim = head_dim
            self.theta = theta

        def forward(
            self,
            position_ids: torch.Tensor,
            dtype: torch.dtype,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            steps = (
                torch_mod.arange(
                    0,
                    self.head_dim,
                    2,
                    device=position_ids.device,
                    dtype=torch_mod.float32,
                )
                / self.head_dim
            )
            inv_freq = 1.0 / (self.theta**steps)
            freqs = torch_mod.einsum("bi,j->bij", position_ids.to(torch_mod.float32), inv_freq)
            emb = torch_mod.cat((freqs, freqs), dim=-1)
            return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)

    class _DraftAttention(module_base):  # type: ignore[valid-type,misc]
        def __init__(self, cfg: GlmDrafterConfig) -> None:
            super().__init__()
            self.num_heads = cfg.num_attention_heads
            self.num_kv_heads = cfg.num_key_value_heads
            self.num_kv_groups = cfg.num_attention_heads // cfg.num_key_value_heads
            self.head_dim = cfg.head_dim
            self.q_proj = nn_mod.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
            self.k_proj = nn_mod.Linear(
                cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False
            )
            self.v_proj = nn_mod.Linear(
                cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False
            )
            self.o_proj = nn_mod.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
            self.q_norm = nn_mod.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
            self.k_norm = nn_mod.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

        def forward(
            self,
            hidden_states: torch.Tensor,
            context_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            bsz, q_len, _ = hidden_states.shape
            ctx_len = context_states.shape[1]
            q = self.q_norm(
                self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
            ).transpose(1, 2)
            k_all = torch_mod.cat([self.k_proj(context_states), self.k_proj(hidden_states)], dim=1)
            v_all = torch_mod.cat([self.v_proj(context_states), self.v_proj(hidden_states)], dim=1)
            k = self.k_norm(
                k_all.view(bsz, ctx_len + q_len, self.num_kv_heads, self.head_dim)
            ).transpose(1, 2)
            v = v_all.view(bsz, ctx_len + q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = _apply_rope(torch_mod, q, k, cos, sin)
            if self.num_kv_groups > 1:
                k = k.repeat_interleave(self.num_kv_groups, dim=1)
                v = v.repeat_interleave(self.num_kv_groups, dim=1)
            attn_out = functional.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )
            merged = attn_out.transpose(1, 2).reshape(bsz, q_len, self.num_heads * self.head_dim)
            projected: torch.Tensor = self.o_proj(merged)
            return projected

    class _DraftMLP(module_base):  # type: ignore[valid-type,misc]
        def __init__(self, cfg: GlmDrafterConfig) -> None:
            super().__init__()
            self.gate_proj = nn_mod.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.up_proj = nn_mod.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.down_proj = nn_mod.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            gated = functional.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
            output: torch.Tensor = self.down_proj(gated)
            return output

    class _DraftLayer(module_base):  # type: ignore[valid-type,misc]
        def __init__(self, cfg: GlmDrafterConfig) -> None:
            super().__init__()
            self.input_layernorm = nn_mod.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.self_attn = _DraftAttention(cfg)
            self.post_attention_layernorm = nn_mod.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.mlp = _DraftMLP(cfg)

        def forward(
            self,
            hidden_states: torch.Tensor,
            context_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            residual = hidden_states
            normed = self.input_layernorm(hidden_states)
            hidden_states = residual + self.self_attn(
                normed, context_states, position_embeddings, attention_mask
            )
            residual = hidden_states
            output: torch.Tensor = residual + self.mlp(self.post_attention_layernorm(hidden_states))
            return output

    class _GlmDSparkDrafter(module_base):  # type: ignore[valid-type,misc]
        def __init__(self, cfg: GlmDrafterConfig) -> None:
            super().__init__()
            self.config = cfg
            width_units = cfg.feature_set.total_width_units
            self.pre_fc_norms = (
                nn_mod.ModuleList(
                    [
                        nn_mod.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
                        for _ in range(width_units)
                    ]
                )
                if cfg.pre_fc_slot_norm == "per_slot_rms"
                else None
            )
            self.fc = nn_mod.Linear(width_units * cfg.hidden_size, cfg.hidden_size, bias=False)
            self.hidden_norm = nn_mod.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.rotary_emb = _RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
            self.layers = nn_mod.ModuleList([_DraftLayer(cfg) for _ in range(cfg.num_layers)])
            self.norm = nn_mod.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.markov_w1 = (
                nn_mod.Embedding(cfg.vocab_size, cfg.markov_rank) if cfg.markov_rank > 0 else None
            )
            self.markov_w2 = (
                nn_mod.Linear(cfg.markov_rank, cfg.vocab_size, bias=False)
                if cfg.markov_rank > 0
                else None
            )
            self.confidence_head = nn_mod.Linear(cfg.hidden_size + cfg.markov_rank, 1, bias=True)
            self.embed_tokens = nn_mod.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.lm_head = nn_mod.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
            self.teacher_norm = nn_mod.RMSNorm(cfg.hidden_size, eps=cfg.teacher_rms_norm_eps)

        def project_context(self, context_features: torch.Tensor) -> torch.Tensor:
            if self.pre_fc_norms is not None:
                chunks = torch_mod.split(context_features, self.config.hidden_size, dim=-1)
                context_features = torch_mod.cat(
                    [norm(chunk) for norm, chunk in zip(self.pre_fc_norms, chunks, strict=True)],
                    dim=-1,
                )
            projected: torch.Tensor = self.hidden_norm(self.fc(context_features))
            return projected

        def compute_teacher_logits(self, raw_m45: torch.Tensor) -> torch.Tensor:
            with torch_mod.no_grad():
                logits: torch.Tensor = self.lm_head(self.teacher_norm(raw_m45))
                return logits

        def forward(
            self,
            draft_token_ids: torch.Tensor,
            context_features: torch.Tensor,
            position_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            prev_token_ids: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor | None]:
            context_states = self.project_context(context_features)
            hidden_states = self.embed_tokens(draft_token_ids)
            position_embeddings = self.rotary_emb(position_ids, hidden_states.dtype)
            for layer in self.layers:
                hidden_states = layer(
                    hidden_states, context_states, position_embeddings, attention_mask
                )
            post_norm = self.norm(hidden_states)
            logits = self.lm_head(post_norm)
            confidence_logits: torch.Tensor | None = None
            if (
                self.markov_w1 is not None
                and self.markov_w2 is not None
                and prev_token_ids is not None
            ):
                prev_emb = self.markov_w1(prev_token_ids.long())
                logits = logits + self.markov_w2(prev_emb)
                conf_input = torch_mod.cat([post_norm, prev_emb], dim=-1)
                confidence_logits = self.confidence_head(conf_input).squeeze(-1)
            elif self.config.markov_rank == 0:
                confidence_logits = self.confidence_head(post_norm).squeeze(-1)
            return {
                "logits": logits,
                "confidence_logits": confidence_logits,
                "hidden_states": post_norm,
            }

    drafter = _GlmDSparkDrafter(config)
    _init_module_weights(torch_mod, drafter)
    _copy_and_freeze_target_tensors(
        torch_mod,
        drafter.embed_tokens,
        drafter.lm_head,
        drafter.teacher_norm,
        frozen_tensors,
    )
    return drafter


__all__ = [
    "DEFAULT_BLOCK_SIZE",
    "DEFAULT_CONTEXT_WINDOW",
    "DEFAULT_HEAD_DIM",
    "DEFAULT_INTERMEDIATE_SIZE",
    "DEFAULT_MARKOV_RANK",
    "DEFAULT_MASK_TOKEN_ID",
    "DEFAULT_NUM_ATTENTION_HEADS",
    "DEFAULT_NUM_KEY_VALUE_HEADS",
    "DEFAULT_NUM_LAYERS",
    "DEFAULT_RMS_NORM_EPS",
    "DEFAULT_ROPE_THETA",
    "DEFAULT_TEACHER_RMS_NORM_EPS",
    "GlmDrafterConfig",
    "ParameterCounts",
    "PreFcSlotNorm",
    "build_document_window_mask",
    "build_glm_dspark_drafter",
    "count_drafter_parameters",
]
