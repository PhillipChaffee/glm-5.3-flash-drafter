"""Paired stream reductions for the usage-weighted A, G, and B experiment."""

from pathlib import Path

import pytest

from glm_flash_drafter import usage_weighted_mean as usage
from glm_flash_drafter.feature_cache import (
    CachedSampleView,
    CacheManifestV3,
    FeatureCacheReader,
    FeatureCacheWriter,
)
from glm_flash_drafter.features import CANONICAL_ARMS, HC_MULT, HIDDEN_SIZE, FeatureSet, FeatureSlot
from glm_flash_drafter.paired_stream_comparison import paired_anchor_interval
from glm_flash_drafter.trainer import derive_feature_block_seed
from gpu.modal_workers import stage3_train
from gpu.modal_workers.usage_weighted_cache import DECODERS, PAIRED_SLOTS, write_paired_sample


def test_shares_match_the_overview_at_every_selected_decoder() -> None:
    report = (
        Path(__file__).resolve().parents[1] / "docs/research/glm-5.3-flash-stream-usage-by-layer.md"
    )
    overview = report.read_text(encoding="utf-8").split("## Detail:")[0]
    rows = {}
    for line in overview.splitlines():
        cells = [s.strip().replace("**", "").removesuffix("%") for s in line.strip("|").split("|")]
        if len(cells) == 5 and cells[0].isdigit():
            rows[int(cells[0])] = tuple(map(int, cells[1:]))
    decoders = {index for arm in "AGB" for index in CANONICAL_ARMS[arm].decoder_indices}
    assert set(rows) == set(range(45))
    assert set(usage.USAGE_SHARES) == decoders
    assert dict(usage.USAGE_SHARES) == {index: rows[index] for index in decoders}
    for layer in decoders:
        assert sum(usage.stream_coefficients(layer)) == pytest.approx(1.0)
    assert usage.stream_coefficients(43) == pytest.approx((49 / 101, 25 / 101, 5 / 101, 22 / 101))
    with pytest.raises(ValueError, match="No usage shares"):
        usage.stream_coefficients(0)


def test_usage_slots_share_raw_initialization_but_not_checkpoint_identity() -> None:
    for arm in "AGB":
        for raw in CANONICAL_ARMS[arm].slots:
            weighted = FeatureSlot(raw.decoder_index, "usage_weighted_mean")
            assert weighted.slot_id != raw.slot_id
            assert weighted.width_units == raw.width_units == 1
            assert derive_feature_block_seed(weighted) == derive_feature_block_seed(raw)


def test_weighted_mean_keeps_the_stream_order_width_and_target_mean() -> None:
    torch = pytest.importorskip("torch")
    streams = torch.eye(HC_MULT, dtype=torch.bfloat16).repeat(1, HIDDEN_SIZE // HC_MULT)
    states = torch.stack((streams, -streams)).unsqueeze(0)
    original = states.clone()
    actual = usage.usage_weighted_mean(states, 42)
    expected = torch.tensor([29 / 101, 34 / 101, 14 / 101, 24 / 101]).repeat(HIDDEN_SIZE // HC_MULT)
    assert actual.shape == (1, 2, HIDDEN_SIZE)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual[0, 0], expected.bfloat16())
    assert torch.equal(actual[0, 1], -expected.bfloat16())
    assert torch.equal(states, original)
    assert torch.equal(usage.reduce_completed_streams(states, (0.25,) * 4), states.mean(dim=-2))
    with pytest.raises(ValueError, match="four completed streams"):
        usage.usage_weighted_mean(states[:, :, 0, :], 42)


def test_paired_cache_preserves_masks_raw_features_and_unweighted_teacher(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    width = 4
    decoded = torch.stack([torch.eye(4).repeat(2, 1, 1) * (i + 1) for i in DECODERS]).bfloat16()
    source_bytes = decoded.transpose(1, 2).contiguous().view(torch.uint16).numpy().tobytes()
    teacher = decoded[-1].mean(dim=1).view(torch.uint16).numpy().tobytes()
    sample = CachedSampleView(0, "r", "f", "val", (7, 8), (1, 1), (0, 1), source_bytes, teacher)
    manifest = CacheManifestV3(3, "target", PAIRED_SLOTS, "M45", width, "bfloat16", {})
    writer = FeatureCacheWriter(tmp_path, manifest, max_shard_bytes=1024**2)
    write_paired_sample(sample, writer, width)
    writer.close()
    slots = (FeatureSlot(44, "usage_weighted_mean"), FeatureSlot(44, "raw_mean"))
    reader = FeatureCacheReader(tmp_path, FeatureSet("check", slots))
    try:
        pair = reader.read_sample(0)
    finally:
        reader.close()
    weighted = torch.tensor([24, 34, 10, 32]).mul(45 / 100).bfloat16().repeat(2, 1)
    assert pair.feature_bytes == weighted.view(torch.uint16).numpy().tobytes() + teacher
    assert pair.teacher_bytes == teacher
    assert pair.loss_mask == (0, 1)
    assert pair.token_ids == (7, 8)


def test_family_resampling_preserves_the_pooled_anchor_effect() -> None:
    raw = {"short": 1.5, "long": 1.5}
    weighted = {"short": 1.0, "long": 1.75}
    interval = paired_anchor_interval(raw, weighted, {"short": 1, "long": 9})
    # Equal family weights give -0.125; the ten held-out anchors give +0.175.
    assert interval.mean == pytest.approx(0.175)
    assert interval.lower_bound == pytest.approx(-0.5)
    assert interval.upper_bound == pytest.approx(0.25)


def test_nonfinite_distance_never_counts_as_a_perfect_prediction() -> None:
    with pytest.raises(ValueError, match=r"opb.*anchor 19"):
        stage3_train._finite_overlaps([0.1, float("nan")], "opb", 19)
