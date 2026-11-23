import json
import math
from pathlib import Path

import pytest

from glm_flash_drafter.drafter import GlmDrafterConfig
from glm_flash_drafter.features import CANONICAL_ARMS, FeatureSlot
from glm_flash_drafter.objectives import LossSummary
from glm_flash_drafter.trainer import (
    RESUME_METADATA_FILENAME,
    ExactResumeMetadata,
    TrainingRunConfig,
    accumulate_loss_summaries,
    accumulate_valid_count_loss,
    assert_matched_shared_init,
    derive_feature_block_seed,
    load_and_verify_resume_metadata,
    save_resume_metadata,
)


def test_valid_count_accumulation_shared_init_seeds_and_resume_checks(tmp_path: Path) -> None:
    assert math.isclose(accumulate_valid_count_loss([(1.0, 1), (1.8, 9)]), 0.28, rel_tol=1e-9)
    assert derive_feature_block_seed(FeatureSlot(43, "raw_mean"), 42) == derive_feature_block_seed(
        CANONICAL_ARMS["H"].slots[-1], 42
    )
    assert_matched_shared_init({"l0": "a"}, {"l0": "a"}, {"M44": "f"}, {"M44": "f", "M20": "1"})
    with pytest.raises(ValueError, match="shared trunk hash mismatch"):
        assert_matched_shared_init({"l0": "a"}, {"l0": "b"}, {}, {})
    meta = ExactResumeMetadata(
        "G",
        100,
        500_000,
        ("M42", "M43", "M44"),
        "none",
        "deadbeef",
        teacher_norm_frozen=True,
        rng_state_hash="00ff",
    )
    save_resume_metadata(tmp_path, meta)
    assert load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none").step == 100
    with pytest.raises(ValueError, match="feature slots mismatch"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["A"], "none")


def test_training_run_config_defaults_drafter_config_and_validation() -> None:
    cfg = TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"])
    assert cfg.seed == 42
    assert cfg.pre_fc_slot_norm == "none"
    drafter_cfg = cfg.to_drafter_config()
    assert isinstance(drafter_cfg, GlmDrafterConfig)
    assert drafter_cfg.feature_set == CANONICAL_ARMS["G"]
    assert drafter_cfg.pre_fc_slot_norm == "none"

    cfg_rms = TrainingRunConfig(
        arm_name="H",
        feature_set=CANONICAL_ARMS["H"],
        seed=7,
        learning_rate=1e-4,
        batch_size=8,
        grad_accum_steps=4,
        total_tokens=2_000_000,
        pre_fc_slot_norm="per_slot_rms",
        weight_decay=0.0,
        warmup_ratio=0.0,
        max_grad_norm=0.5,
        checkpoint_every_steps=100,
    )
    assert cfg_rms.to_drafter_config().pre_fc_slot_norm == "per_slot_rms"

    with pytest.raises(ValueError, match="arm_name"):
        TrainingRunConfig(arm_name="  ", feature_set=CANONICAL_ARMS["G"])
    with pytest.raises(ValueError, match="seed"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], seed=-1)
    with pytest.raises(ValueError, match="seed"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], seed=True)
    with pytest.raises(ValueError, match="learning_rate"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], learning_rate=0.0)
    with pytest.raises(ValueError, match="learning_rate"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], learning_rate=float("inf"))
    with pytest.raises(ValueError, match="batch_size"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], batch_size=0)
    with pytest.raises(ValueError, match="grad_accum_steps"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], grad_accum_steps=0)
    with pytest.raises(ValueError, match="total_tokens"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], total_tokens=0)
    with pytest.raises(ValueError, match="pre_fc_slot_norm"):
        TrainingRunConfig(
            arm_name="G",
            feature_set=CANONICAL_ARMS["G"],
            pre_fc_slot_norm="layer_norm",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="weight_decay"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], weight_decay=-0.1)
    with pytest.raises(ValueError, match="weight_decay"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], weight_decay=float("nan"))
    with pytest.raises(ValueError, match="warmup_ratio"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], warmup_ratio=-0.01)
    with pytest.raises(ValueError, match="warmup_ratio"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], warmup_ratio=1.0)
    with pytest.raises(ValueError, match="max_grad_norm"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], max_grad_norm=0.0)
    with pytest.raises(ValueError, match="checkpoint_every_steps"):
        TrainingRunConfig(arm_name="G", feature_set=CANONICAL_ARMS["G"], checkpoint_every_steps=0)


def test_derive_feature_block_seed_determinism_and_separation() -> None:
    slot_g = CANONICAL_ARMS["G"].slots[-1]
    slot_h = CANONICAL_ARMS["H"].slots[-1]
    assert slot_g.slot_id == "M44"
    assert slot_h.slot_id == "M44"
    seed_g = derive_feature_block_seed(slot_g, base_seed=42)
    seed_h = derive_feature_block_seed(slot_h, base_seed=42)
    assert seed_g == seed_h
    assert seed_g >= 0

    diff_slot = derive_feature_block_seed(FeatureSlot(42, "raw_mean"), base_seed=42)
    diff_norm = derive_feature_block_seed(FeatureSlot(43, "raw_mean", "per_slot_rms"), base_seed=42)
    diff_base = derive_feature_block_seed(slot_g, base_seed=43)
    assert len({seed_g, diff_slot, diff_norm, diff_base}) == 4

    with pytest.raises(ValueError, match="base_seed"):
        derive_feature_block_seed(slot_g, base_seed=-1)
    with pytest.raises(ValueError, match="base_seed"):
        derive_feature_block_seed(slot_g, base_seed=True)


def test_assert_matched_shared_init_edge_cases() -> None:
    assert_matched_shared_init({}, {}, {}, {})
    assert_matched_shared_init(
        {"l0": "h0", "l1": "h1"},
        {"l1": "h1", "l0": "h0"},
        {"M42": "a", "M44": "c"},
        {"M44": "c", "M20": "x"},
    )

    with pytest.raises(ValueError, match="shared trunk hash mismatch"):
        assert_matched_shared_init({"l0": "a"}, {"l0": "a", "l1": "b"}, {}, {})
    with pytest.raises(ValueError, match="shared trunk hash mismatch"):
        assert_matched_shared_init({"l0": "a", "l1": "b"}, {"l0": "a"}, {}, {})
    with pytest.raises(ValueError, match="shared fc block hash mismatch"):
        assert_matched_shared_init({"l0": "a"}, {"l0": "a"}, {"M44": "f"}, {"M44": "g"})


def test_accumulate_valid_count_loss_and_summaries() -> None:
    assert math.isclose(
        accumulate_valid_count_loss([(0.0, 0), (1.0, 1), (1.8, 9)]), 0.28, rel_tol=1e-9
    )

    summaries = [
        LossSummary(token_loss=0.8, conf_loss=0.2, total_loss=1.0, valid_count=1),
        LossSummary(token_loss=0.15, conf_loss=0.05, total_loss=0.2, valid_count=9),
    ]
    assert math.isclose(accumulate_loss_summaries(summaries), 0.28, rel_tol=1e-9)

    with pytest.raises(ValueError, match="non-empty"):
        accumulate_valid_count_loss([])
    with pytest.raises(ValueError, match="finite"):
        accumulate_valid_count_loss([(float("nan"), 1)])
    with pytest.raises(ValueError, match="finite"):
        accumulate_valid_count_loss([(float("inf"), 1)])
    with pytest.raises(ValueError, match="valid_count"):
        accumulate_valid_count_loss([(1.0, -1)])
    with pytest.raises(ValueError, match="valid_count"):
        accumulate_valid_count_loss([(1.0, True)])
    with pytest.raises(ValueError, match="zero valid_count"):
        accumulate_valid_count_loss([(0.5, 0), (1.0, 2)])
    with pytest.raises(ValueError, match="positive"):
        accumulate_valid_count_loss([(0.0, 0), (0.0, 0)])


def test_exact_resume_metadata_validation_and_persistence(tmp_path: Path) -> None:
    meta = ExactResumeMetadata(
        arm_name="G",
        step=0,
        tokens_seen=0,
        feature_slot_ids=("M42", "M43", "M44"),
        pre_fc_slot_norm="per_slot_rms",
        data_cursor_hash="cursor123",
        teacher_norm_frozen=True,
        rng_state_hash="rng456",
    )
    saved_path = save_resume_metadata(tmp_path / "nested_ckpt", meta)
    assert saved_path == tmp_path / "nested_ckpt" / RESUME_METADATA_FILENAME
    loaded = load_and_verify_resume_metadata(
        tmp_path / "nested_ckpt", CANONICAL_ARMS["G"], "per_slot_rms"
    )
    assert loaded == meta

    with pytest.raises(ValueError, match="pre_fc_slot_norm mismatch"):
        load_and_verify_resume_metadata(tmp_path / "nested_ckpt", CANONICAL_ARMS["G"], "none")

    with pytest.raises(ValueError, match="pre_fc_slot_norm"):
        load_and_verify_resume_metadata(
            tmp_path / "nested_ckpt", CANONICAL_ARMS["G"], "invalid_norm"
        )

    with pytest.raises(FileNotFoundError):
        load_and_verify_resume_metadata(tmp_path / "missing_dir", CANONICAL_ARMS["G"], "none")

    with pytest.raises(ValueError, match="teacher_norm"):
        ExactResumeMetadata(
            "G",
            1,
            10,
            ("M42", "M43", "M44"),
            "none",
            "abc",
            teacher_norm_frozen=False,
            rng_state_hash="def",
        )
    with pytest.raises(ValueError, match="feature_slot_ids"):
        ExactResumeMetadata(
            "G", 1, 10, (), "none", "abc", teacher_norm_frozen=True, rng_state_hash="def"
        )
    with pytest.raises(ValueError, match="feature_slot_ids"):
        ExactResumeMetadata(
            "G", 1, 10, ("M42", ""), "none", "abc", teacher_norm_frozen=True, rng_state_hash="def"
        )
    with pytest.raises(ValueError, match="step"):
        ExactResumeMetadata(
            "G", -1, 10, ("M42",), "none", "abc", teacher_norm_frozen=True, rng_state_hash="def"
        )
    with pytest.raises(ValueError, match="tokens_seen"):
        ExactResumeMetadata(
            "G", 1, -1, ("M42",), "none", "abc", teacher_norm_frozen=True, rng_state_hash="def"
        )
    with pytest.raises(ValueError, match="data_cursor_hash"):
        ExactResumeMetadata(
            "G", 1, 10, ("M42",), "none", "", teacher_norm_frozen=True, rng_state_hash="def"
        )
    with pytest.raises(ValueError, match="rng_state_hash"):
        ExactResumeMetadata(
            "G", 1, 10, ("M42",), "none", "abc", teacher_norm_frozen=True, rng_state_hash=""
        )


def test_load_resume_metadata_rejects_unfrozen_and_malformed_json(tmp_path: Path) -> None:
    meta_file = tmp_path / RESUME_METADATA_FILENAME

    base_payload: dict[str, object] = {
        "arm_name": "G",
        "step": 10,
        "tokens_seen": 1000,
        "feature_slot_ids": ["M42", "M43", "M44"],
        "pre_fc_slot_norm": "none",
        "data_cursor_hash": "deadbeef",
        "teacher_norm_frozen": True,
        "rng_state_hash": "00ff",
    }

    unfrozen = dict(base_payload, teacher_norm_frozen=False)
    meta_file.write_text(json.dumps(unfrozen), encoding="utf-8")
    with pytest.raises(ValueError, match="teacher_norm"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none")

    meta_file.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none")

    missing_key = dict(base_payload)
    missing_key.pop("rng_state_hash")
    meta_file.write_text(json.dumps(missing_key), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none")

    extra_key = dict(base_payload, extra_field=123)
    meta_file.write_text(json.dumps(extra_key), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none")

    bad_bool_int = dict(base_payload, step=True)
    meta_file.write_text(json.dumps(bad_bool_int), encoding="utf-8")
    with pytest.raises(ValueError, match="step"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none")

    bad_str = dict(base_payload, arm_name=123)
    meta_file.write_text(json.dumps(bad_str), encoding="utf-8")
    with pytest.raises(ValueError, match="arm_name"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none")

    bad_slots = dict(base_payload, feature_slot_ids="M42")
    meta_file.write_text(json.dumps(bad_slots), encoding="utf-8")
    with pytest.raises(ValueError, match="feature_slot_ids"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none")

    bad_slot_elem = dict(base_payload, feature_slot_ids=["M42", 43])
    meta_file.write_text(json.dumps(bad_slot_elem), encoding="utf-8")
    with pytest.raises(ValueError, match="feature_slot_ids"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none")

    bad_frozen_type = dict(base_payload, teacher_norm_frozen="true")
    meta_file.write_text(json.dumps(bad_frozen_type), encoding="utf-8")
    with pytest.raises(TypeError, match="teacher_norm_frozen"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none")

    bad_norm = dict(base_payload, pre_fc_slot_norm="batch_norm")
    meta_file.write_text(json.dumps(bad_norm), encoding="utf-8")
    with pytest.raises(ValueError, match="pre_fc_slot_norm"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none")
