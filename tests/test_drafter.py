from __future__ import annotations

import importlib
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from glm_flash_drafter.drafter import (
    GlmDrafterConfig,
    ParameterCounts,
    _copy_and_freeze_target_tensors,
    build_document_window_mask,
    build_glm_dspark_drafter,
    count_drafter_parameters,
)
from glm_flash_drafter.features import CANONICAL_ARMS, HIDDEN_SIZE, VOCAB_SIZE

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

    import torch
    from torch import nn


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], tag: str) -> None:
        self.shape = shape
        self.tag = tag
        self.requires_grad = True
        self.detached = False
        self.copied_from: _FakeTensor | None = None

    def detach(self) -> _FakeTensor:
        detached = _FakeTensor(self.shape, f"{self.tag}:detached")
        detached.detached = True
        return detached

    def copy_(self, source: _FakeTensor) -> _FakeTensor:
        self.copied_from = source
        return self


class _FakeModule:
    def __init__(self, shape: tuple[int, ...], tag: str) -> None:
        self.weight = _FakeTensor(shape, tag)

    def parameters(self) -> tuple[_FakeTensor, ...]:
        return (self.weight,)


def test_parameter_counts_and_document_window_mask_blocks_cross_doc_and_beyond_2048() -> None:
    c3 = count_drafter_parameters(GlmDrafterConfig(feature_set=CANONICAL_ARMS["G"]))
    c6 = count_drafter_parameters(GlmDrafterConfig(feature_set=CANONICAL_ARMS["H"]))
    assert c3.frozen == 1_268_781_056
    assert c3.markov_params == 79_298_560
    assert c3.trainable == 1_220_203_393
    assert c6.trainable == 1_270_535_041
    mask = build_document_window_mask(
        8,
        (0, 0, 0, 0, 1, 1, 1, 1, 1, 1),
        anchor_doc_id=1,
        block_size=8,
        context_window=3,
    )
    assert len(mask) == 8
    assert all(
        row[:10] == (False, False, False, False, False, True, True, True, False, False)
        and row[10:] == (True,) * 8
        for row in mask
    )


def test_config_defaults_and_parameter_breakdown() -> None:
    config = GlmDrafterConfig(feature_set=CANONICAL_ARMS["H"])
    assert config.num_layers == 5
    assert config.hidden_size == HIDDEN_SIZE
    assert config.intermediate_size == 12_288
    assert config.num_attention_heads == 64
    assert config.num_key_value_heads == 64
    assert config.head_dim == 64
    assert config.vocab_size == VOCAB_SIZE
    assert config.rope_theta == 10_000.0
    assert config.block_size == 8
    assert config.mask_token_id == 154_856
    assert config.context_window == 2048
    assert config.markov_rank == 256
    assert config.pre_fc_slot_norm == "none"
    assert config.rms_norm_eps == 1e-5
    assert config.teacher_rms_norm_eps == 1e-5

    counts = count_drafter_parameters(config)
    assert isinstance(counts, ParameterCounts)
    assert counts.total == counts.frozen + counts.trainable
    assert counts.fc_params == 6 * HIDDEN_SIZE * HIDDEN_SIZE
    assert counts.pre_fc_norm_params == 0
    assert counts.confidence_params == HIDDEN_SIZE + 256 + 1

    normed_config = GlmDrafterConfig(
        feature_set=CANONICAL_ARMS["H"],
        pre_fc_slot_norm="per_slot_rms",
    )
    normed_counts = count_drafter_parameters(normed_config)
    assert normed_counts.pre_fc_norm_params == 6 * HIDDEN_SIZE
    assert normed_counts.trainable == counts.trainable + 6 * HIDDEN_SIZE

    no_markov_config = GlmDrafterConfig(
        feature_set=CANONICAL_ARMS["G"],
        markov_rank=0,
    )
    no_markov_counts = count_drafter_parameters(no_markov_config)
    assert no_markov_counts.markov_params == 0
    assert no_markov_counts.confidence_params == HIDDEN_SIZE + 1


def test_config_validation() -> None:
    arm = CANONICAL_ARMS["G"]
    with pytest.raises(ValueError, match="num_layers"):
        GlmDrafterConfig(feature_set=arm, num_layers=0)
    with pytest.raises(ValueError, match="hidden_size"):
        GlmDrafterConfig(feature_set=arm, hidden_size=0)
    with pytest.raises(ValueError, match="intermediate_size"):
        GlmDrafterConfig(feature_set=arm, intermediate_size=0)
    with pytest.raises(ValueError, match="num_attention_heads"):
        GlmDrafterConfig(feature_set=arm, num_attention_heads=0)
    with pytest.raises(ValueError, match="num_key_value_heads"):
        GlmDrafterConfig(feature_set=arm, num_key_value_heads=0)
    with pytest.raises(ValueError, match="divisible"):
        GlmDrafterConfig(feature_set=arm, num_attention_heads=64, num_key_value_heads=3)
    with pytest.raises(ValueError, match="head_dim"):
        GlmDrafterConfig(feature_set=arm, head_dim=0)
    with pytest.raises(ValueError, match="vocab_size"):
        GlmDrafterConfig(feature_set=arm, vocab_size=0)
    with pytest.raises(ValueError, match="rope_theta"):
        GlmDrafterConfig(feature_set=arm, rope_theta=0.0)
    with pytest.raises(ValueError, match="block_size"):
        GlmDrafterConfig(feature_set=arm, block_size=0)
    with pytest.raises(ValueError, match="mask_token_id"):
        GlmDrafterConfig(feature_set=arm, mask_token_id=VOCAB_SIZE)
    with pytest.raises(ValueError, match="context_window"):
        GlmDrafterConfig(feature_set=arm, context_window=-1)
    with pytest.raises(ValueError, match="markov_rank"):
        GlmDrafterConfig(feature_set=arm, markov_rank=-1)
    with pytest.raises(ValueError, match="rms_norm_eps"):
        GlmDrafterConfig(feature_set=arm, rms_norm_eps=0.0)
    with pytest.raises(ValueError, match="teacher_rms_norm_eps"):
        GlmDrafterConfig(feature_set=arm, teacher_rms_norm_eps=0.0)


def test_document_window_mask_edge_cases_and_validation() -> None:
    mask_at_zero = build_document_window_mask(0, (0, 0, 0), anchor_doc_id=0, block_size=4)
    assert len(mask_at_zero) == 4
    assert all(row == (False, False, False, True, True, True, True) for row in mask_at_zero)

    empty_ctx = build_document_window_mask(0, (), anchor_doc_id=0, block_size=2)
    assert empty_ctx == ((True, True), (True, True))

    long_docs = (1,) * 2060
    mask_2048 = build_document_window_mask(
        anchor_position=2055,
        context_doc_ids=long_docs,
        anchor_doc_id=1,
        block_size=8,
        context_window=2048,
    )
    row0 = mask_2048[0]
    assert len(row0) == 2060 + 8
    assert sum(row0[:2060]) == 2048
    assert not any(row0[:7])
    assert all(row0[7:2055])
    assert not any(row0[2055:2060])
    assert all(row0[2060:])

    with pytest.raises(ValueError, match="anchor_position"):
        build_document_window_mask(-1, (0,), anchor_doc_id=0)
    with pytest.raises(ValueError, match="block_size"):
        build_document_window_mask(0, (0,), anchor_doc_id=0, block_size=0)
    with pytest.raises(ValueError, match="context_window"):
        build_document_window_mask(0, (0,), anchor_doc_id=0, context_window=-1)


def test_build_glm_dspark_drafter_requires_torch_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing_torch(name: str) -> object:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(importlib, "import_module", _missing_torch)
    config = GlmDrafterConfig(feature_set=CANONICAL_ARMS["G"])
    with pytest.raises(RuntimeError, match="PyTorch"):
        build_glm_dspark_drafter(config, {})


def test_copy_and_freeze_target_tensors_validates_keys_shapes_and_freezes() -> None:
    no_grad_entered = False

    @contextmanager
    def _no_grad() -> Iterator[None]:
        nonlocal no_grad_entered
        no_grad_entered = True
        yield

    fake_torch = cast("ModuleType", SimpleNamespace(no_grad=_no_grad))
    embed = _FakeModule((6, 4), "embed")
    lm_head = _FakeModule((6, 4), "lm_head")
    teacher_norm = _FakeModule((4,), "teacher_norm")

    def _call(tensors: dict[str, _FakeTensor]) -> None:
        _copy_and_freeze_target_tensors(
            fake_torch,
            cast("nn.Embedding", embed),
            cast("nn.Linear", lm_head),
            cast("nn.RMSNorm", teacher_norm),
            cast("dict[str, torch.Tensor]", tensors),
        )

    with pytest.raises(ValueError, match="missing"):
        _call(
            {
                "embed_tokens": _FakeTensor((6, 4), "src_embed"),
                "lm_head": _FakeTensor((6, 4), "src_lm_head"),
            }
        )

    with pytest.raises(ValueError, match="unknown"):
        _call(
            {
                "embed_tokens": _FakeTensor((6, 4), "src_embed"),
                "lm_head": _FakeTensor((6, 4), "src_lm_head"),
                "teacher_norm": _FakeTensor((4,), "src_norm"),
                "extra_weight": _FakeTensor((4,), "src_extra"),
            }
        )

    with pytest.raises(ValueError, match="shape"):
        _call(
            {
                "embed_tokens": _FakeTensor((1, 4), "broadcast_mismatch"),
                "lm_head": _FakeTensor((6, 4), "src_lm_head"),
                "teacher_norm": _FakeTensor((4,), "src_norm"),
            }
        )

    _call(
        {
            "embed_tokens": _FakeTensor((6, 4), "src_embed"),
            "lm_head": _FakeTensor((6, 4), "src_lm_head"),
            "teacher_norm": _FakeTensor((4,), "src_norm"),
        }
    )

    assert no_grad_entered is True
    for module, expected_tag in (
        (embed, "src_embed:detached"),
        (lm_head, "src_lm_head:detached"),
        (teacher_norm, "src_norm:detached"),
    ):
        assert module.weight.copied_from is not None
        assert module.weight.copied_from.detached is True
        assert module.weight.copied_from.tag == expected_tag
        assert module.weight.requires_grad is False
