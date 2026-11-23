import builtins
import sys

import pytest

from glm_flash_drafter.drafter import (
    GlmDrafterConfig,
    ParameterCounts,
    build_document_window_mask,
    build_glm_dspark_drafter,
    count_drafter_parameters,
)
from glm_flash_drafter.features import CANONICAL_ARMS, HIDDEN_SIZE, VOCAB_SIZE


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
    real_import = builtins.__import__

    def _block_torch(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", _block_torch)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    config = GlmDrafterConfig(feature_set=CANONICAL_ARMS["G"])
    with pytest.raises(RuntimeError, match="PyTorch"):
        build_glm_dspark_drafter(config, {})
