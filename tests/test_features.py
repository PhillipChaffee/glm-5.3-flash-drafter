import pytest

from glm_flash_drafter.features import (
    CANONICAL_ARMS,
    DENSE_FFN_DECODER_INDICES,
    DSA_DECODER_INDICES,
    HC_MULT,
    HIDDEN_SIZE,
    NUM_DECODER_LAYERS,
    VOCAB_SIZE,
    CapturePoolPlan,
    FeatureSet,
    FeatureSlot,
    build_capture_pool_plan,
    deduplicate_arms,
)


def test_target_model_constants() -> None:
    assert NUM_DECODER_LAYERS == 45
    assert HIDDEN_SIZE == 4096
    assert VOCAB_SIZE == 154_880
    assert HC_MULT == 4
    assert DSA_DECODER_INDICES == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43)
    assert DENSE_FFN_DECODER_INDICES == (0, 1, 2)


def test_canonical_arms_match_zero_indexed_contract_and_widths() -> None:
    assert CANONICAL_ARMS["H"].decoder_indices == (19, 27, 31, 35, 39, 43)
    assert CANONICAL_ARMS["H"].projected_input_dim == 24_576
    assert CANONICAL_ARMS["A"].decoder_indices == (42, 43, 44)
    assert CANONICAL_ARMS["B"].decoder_indices == (8, 17, 26, 35, 44)
    assert [s.slot_id for s in CANONICAL_ARMS["D"].slots] == [
        "B45.S0",
        "B45.S1",
        "B45.S2",
        "B45.S3",
        "B30.S0",
    ]
    assert CANONICAL_ARMS["E"].decoder_indices == (2, 41, 42, 43)
    assert CANONICAL_ARMS["F"].decoder_indices == (2, 3, 41, 42, 43)
    assert CANONICAL_ARMS["G"].decoder_indices == (41, 42, 43)
    assert FeatureSlot(44, "concat4").width_units == 4


def test_capture_pool_plan_and_deduplication() -> None:
    mixed = build_capture_pool_plan(full_stream_control=False)
    assert mixed.full_stream_decoders == (2, 3, 8, 17, 26, 29, 31, 35, 41, 42, 43, 44)
    assert mixed.mean_only_decoders == (19, 27, 39)
    assert mixed.total_vectors_per_token == 52

    full = build_capture_pool_plan(full_stream_control=True)
    assert len(full.full_stream_decoders) == 15
    assert full.mean_only_decoders == ()
    assert full.total_vectors_per_token == 61

    assert (
        len(deduplicate_arms([CANONICAL_ARMS["G"], FeatureSet("C", CANONICAL_ARMS["G"].slots)]))
        == 1
    )
    assert (
        len(
            deduplicate_arms(
                [CANONICAL_ARMS["G"], FeatureSet("C", tuple(reversed(CANONICAL_ARMS["G"].slots)))]
            )
        )
        == 2
    )


def test_feature_slot_properties_and_validation() -> None:
    mean_slot = FeatureSlot(43, "raw_mean")
    assert mean_slot.boundary_index == 44
    assert mean_slot.width_units == 1
    assert mean_slot.slot_id == "M44"

    stream_slot = FeatureSlot(29, "stream_0")
    assert stream_slot.boundary_index == 30
    assert stream_slot.width_units == 1
    assert stream_slot.slot_id == "B30.S0"

    concat_slot = FeatureSlot(44, "concat4")
    assert concat_slot.boundary_index == 45
    assert concat_slot.width_units == 4
    assert concat_slot.slot_id == "B45.concat4"

    with pytest.raises(ValueError, match="decoder_index"):
        FeatureSlot(-1, "raw_mean")
    with pytest.raises(ValueError, match="decoder_index"):
        FeatureSlot(NUM_DECODER_LAYERS, "raw_mean")
    with pytest.raises(ValueError, match="normalization"):
        FeatureSlot(44, "raw_mean", normalization="")


def test_feature_set_properties_and_validation() -> None:
    arm_d = CANONICAL_ARMS["D"]
    assert arm_d.total_width_units == 5
    assert arm_d.projected_input_dim == 5 * HIDDEN_SIZE
    assert arm_d.decoder_indices == (44, 29)

    concat_arm = FeatureSet(
        "concat_test", (FeatureSlot(44, "concat4"), FeatureSlot(29, "stream_0"))
    )
    assert concat_arm.total_width_units == 5
    assert concat_arm.projected_input_dim == 5 * HIDDEN_SIZE

    with pytest.raises(ValueError, match="name"):
        FeatureSet("", (FeatureSlot(44, "raw_mean"),))
    with pytest.raises(ValueError, match="slots"):
        FeatureSet("empty", ())


def test_capture_pool_plan_validation() -> None:
    with pytest.raises(ValueError, match="overlap"):
        CapturePoolPlan(full_stream_decoders=(44,), mean_only_decoders=(44,))
    with pytest.raises(ValueError, match="decoder index"):
        CapturePoolPlan(full_stream_decoders=(45,), mean_only_decoders=())
    with pytest.raises(ValueError, match="teacher_decoder"):
        CapturePoolPlan(full_stream_decoders=(44,), mean_only_decoders=(), teacher_decoder=45)


def test_deduplicate_arms_distinguishes_normalization() -> None:
    raw = FeatureSet("G", (FeatureSlot(41, "raw_mean", "none"),))
    normed = FeatureSet("C", (FeatureSlot(41, "raw_mean", "rmsnorm"),))
    assert len(deduplicate_arms([raw, normed])) == 2
