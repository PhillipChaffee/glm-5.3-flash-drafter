import json
import struct
from pathlib import Path

import pytest

from glm_flash_drafter.feature_cache import (
    BF16_VECTOR_BYTES,
    INDEX_RECORD_BYTES,
    TOKEN_META_BYTES_PER_POS,
    ByteBudgetQueue,
    CachedSampleView,
    CacheManifestV3,
    FeatureCacheReader,
    FeatureCacheWriter,
    compute_payload_bytes,
)
from glm_flash_drafter.features import FeatureSet, FeatureSlot


def _encode_bf16(values: list[float]) -> bytes:
    encoded: list[int] = []
    for value in values:
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        encoded.append(bits >> 16)
    return struct.pack(f"<{len(encoded)}H", *encoded)


def _decode_bf16(payload: bytes) -> list[float]:
    count = len(payload) // 2
    words = struct.unpack(f"<{count}H", payload)
    return [struct.unpack("<f", struct.pack("<I", word << 16))[0] for word in words]


def test_compute_payload_bytes_and_byte_budget_queue_blocks_oversized_backlog() -> None:
    assert BF16_VECTOR_BYTES == 8192
    assert TOKEN_META_BYTES_PER_POS == 6
    assert INDEX_RECORD_BYTES == 56
    assert compute_payload_bytes(1, 49) == 401_414
    assert compute_payload_bytes(1, 7) == 57_350
    assert compute_payload_bytes(2, 1, num_samples=3) == 2 * (8192 + 6) + 3 * 56

    queue = ByteBudgetQueue(max_bytes=1024)
    assert queue.queued_bytes == 0
    assert queue.try_push(b"x" * 600) is True
    assert queue.try_push(b"y" * 600) is False
    assert queue.queued_bytes == 600
    assert len(queue.pop()) == 600
    assert queue.try_push(b"y" * 600) is True
    assert queue.queued_bytes == 600
    assert queue.pop() == b"y" * 600
    assert queue.queued_bytes == 0


def test_compute_payload_bytes_and_queue_validation() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        compute_payload_bytes(-1, 1)
    with pytest.raises(ValueError, match="non-negative"):
        compute_payload_bytes(1, -1)
    with pytest.raises(ValueError, match="non-negative"):
        compute_payload_bytes(1, 1, num_samples=-1)
    with pytest.raises(ValueError, match="max_bytes"):
        ByteBudgetQueue(max_bytes=0)

    queue = ByteBudgetQueue(max_bytes=16)
    with pytest.raises(IndexError, match="empty"):
        queue.pop()


def test_writer_flushes_single_oversized_sample_and_reader_copies_only_requested_slots(
    tmp_path: Path,
) -> None:
    slots = tuple(FeatureSlot(i, "raw_mean") for i in (2, 41, 42, 43))
    manifest = CacheManifestV3(
        3,
        "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
        slots,
        "M45",
        2,
        "bfloat16",
        {"precision": "bf16"},
    )
    writer = FeatureCacheWriter(tmp_path, manifest, max_shard_bytes=16)
    writer.write_sample(
        "r1",
        "f1",
        "val",
        (10, 11),
        (1, 1),
        (1, 1),
        {"M3": b"AAAA1111", "M42": b"BBBB2222", "M43": b"CCCC3333", "M44": b"DDDD4444"},
        b"TTTT9999",
    )
    writer.close()

    assert (tmp_path / "manifest.json").is_file()
    assert (tmp_path / "samples.idx").stat().st_size == INDEX_RECORD_BYTES
    assert (tmp_path / "shard_00000.bin").is_file()

    reader = FeatureCacheReader(
        tmp_path,
        FeatureSet("sub", (FeatureSlot(43, "raw_mean"), FeatureSlot(2, "raw_mean"))),
    )
    sample = reader.read_sample(0)
    assert isinstance(sample, CachedSampleView)
    assert sample.feature_bytes == b"DDDD4444AAAA1111"
    assert sample.teacher_bytes == b"TTTT9999"
    assert reader.last_read_slot_count == 2
    assert sample.sample_index == 0
    assert sample.record_id == "r1"
    assert sample.family == "f1"
    assert sample.split == "val"
    assert sample.token_ids == (10, 11)
    assert sample.attention_mask == (1, 1)
    assert sample.loss_mask == (1, 1)
    reader.close()

    with pytest.raises(ValueError, match="missing required slot"):
        FeatureCacheReader(tmp_path, FeatureSet("bad", (FeatureSlot(35, "raw_mean"),)))


def test_reader_derives_raw_mean_and_concat4_from_four_streams(tmp_path: Path) -> None:
    stream_slots = (
        FeatureSlot(44, "stream_0"),
        FeatureSlot(44, "stream_1"),
        FeatureSlot(44, "stream_2"),
        FeatureSlot(44, "stream_3"),
    )
    manifest = CacheManifestV3(
        3,
        "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
        stream_slots,
        "M45",
        2,
        "bfloat16",
        {"precision": "bf16"},
    )
    s0 = _encode_bf16([1.0, 2.0, 4.0, 8.0])
    s1 = _encode_bf16([1.0, 6.0, 4.0, 0.0])
    s2 = _encode_bf16([3.0, 2.0, 8.0, 4.0])
    s3 = _encode_bf16([3.0, 6.0, 0.0, 4.0])
    teacher = _encode_bf16([0.5, 1.5, 2.5, 3.5])

    writer = FeatureCacheWriter(tmp_path, manifest, max_shard_bytes=1024)
    writer.write_sample(
        "r_streams",
        "code",
        "train",
        (100, 200),
        (1, 1),
        (0, 1),
        {"B45.S0": s0, "B45.S1": s1, "B45.S2": s2, "B45.S3": s3},
        teacher,
    )
    writer.close()

    mean_reader = FeatureCacheReader(
        tmp_path,
        FeatureSet("derived_mean", (FeatureSlot(44, "raw_mean"),)),
    )
    mean_sample = mean_reader.read_sample(0)
    assert _decode_bf16(mean_sample.feature_bytes) == [2.0, 4.0, 4.0, 4.0]
    assert mean_reader.last_read_slot_count == 4
    mean_reader.close()

    concat_reader = FeatureCacheReader(
        tmp_path,
        FeatureSet("derived_concat", (FeatureSlot(44, "concat4"),)),
    )
    concat_sample = concat_reader.read_sample(0)
    assert concat_sample.feature_bytes == s0 + s1 + s2 + s3
    assert concat_reader.last_read_slot_count == 4
    concat_reader.close()


def test_multi_shard_rollover_and_bounded_lru_mmap_pool(tmp_path: Path) -> None:
    slots = (FeatureSlot(43, "raw_mean"),)
    manifest = CacheManifestV3(
        3,
        "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
        slots,
        "M45",
        2,
        "bfloat16",
        {"precision": "bf16"},
    )
    # Each sample: 6*1 meta + 4 feature + 4 teacher = 14 bytes; max_shard_bytes=30 fits 2 per shard.
    writer = FeatureCacheWriter(tmp_path, manifest, max_shard_bytes=30)
    for idx in range(5):
        tag = f"{idx:04d}".encode("ascii")
        writer.write_sample(
            f"rec-{idx}",
            "math",
            "train",
            (idx + 1,),
            (1,),
            (1,),
            {"M44": tag},
            b"T" + tag[1:],
        )
    writer.close()
    # Calling close twice is idempotent.
    writer.close()

    shards = sorted(tmp_path.glob("shard_*.bin"))
    assert len(shards) == 3

    reader = FeatureCacheReader(
        tmp_path,
        FeatureSet("single", slots),
        max_open_mmaps=2,
    )
    # Re-reading samples in the same shard exercises the LRU cache hit path,
    # and spanning 3 shards with max_open_mmaps=2 exercises LRU eviction.
    for idx in (0, 1, 2, 3, 4, 0, 2):
        sample = reader.read_sample(idx)
        assert sample.feature_bytes == f"{idx:04d}".encode("ascii")
        assert sample.record_id == f"rec-{idx}"
        assert len(reader._mmap_pool) <= 2

    with pytest.raises(IndexError, match="sample_index"):
        reader.read_sample(5)
    with pytest.raises(IndexError, match="sample_index"):
        reader.read_sample(-1)
    reader.close()
    assert len(reader._mmap_pool) == 0


def test_manifest_and_writer_validation_errors(tmp_path: Path) -> None:
    slot = FeatureSlot(43, "raw_mean")
    with pytest.raises(ValueError, match="version"):
        CacheManifestV3(2, "rev", (slot,), "M45", 2, "bfloat16", {})
    with pytest.raises(ValueError, match="target_revision"):
        CacheManifestV3(3, "", (slot,), "M45", 2, "bfloat16", {})
    with pytest.raises(ValueError, match="slots"):
        CacheManifestV3(3, "rev", (), "M45", 2, "bfloat16", {})
    with pytest.raises(ValueError, match="duplicate"):
        CacheManifestV3(3, "rev", (slot, slot), "M45", 2, "bfloat16", {})
    with pytest.raises(ValueError, match="teacher_slot_id"):
        CacheManifestV3(3, "rev", (slot,), "", 2, "bfloat16", {})
    with pytest.raises(ValueError, match="hidden_size"):
        CacheManifestV3(3, "rev", (slot,), "M45", 0, "bfloat16", {})
    with pytest.raises(ValueError, match="dtype"):
        CacheManifestV3(3, "rev", (slot,), "M45", 2, "float32", {})

    manifest = CacheManifestV3(3, "rev", (slot,), "M45", 2, "bfloat16", {})
    with pytest.raises(ValueError, match="max_shard_bytes"):
        FeatureCacheWriter(tmp_path, manifest, max_shard_bytes=0)

    writer = FeatureCacheWriter(tmp_path, manifest, max_shard_bytes=1024)
    with pytest.raises(ValueError, match="empty"):
        writer.write_sample("r", "f", "s", (), (), (), {"M44": b""}, b"")
    with pytest.raises(ValueError, match="length"):
        writer.write_sample("r", "f", "s", (1, 2), (1,), (1, 1), {"M44": b"12345678"}, b"12345678")
    with pytest.raises(ValueError, match="slot"):
        writer.write_sample("r", "f", "s", (1,), (1,), (1,), {}, b"1234")
    with pytest.raises(ValueError, match="bytes"):
        writer.write_sample("r", "f", "s", (1,), (1,), (1,), {"M44": b"12"}, b"1234")
    with pytest.raises(ValueError, match="teacher_bytes"):
        writer.write_sample("r", "f", "s", (1,), (1,), (1,), {"M44": b"1234"}, b"12")

    writer.write_sample("r0", "f", "s", (1,), (1,), (1,), {"M44": b"1234"}, b"5678")
    writer.close()

    with pytest.raises(RuntimeError, match="closed"):
        writer.write_sample("r1", "f", "s", (1,), (1,), (1,), {"M44": b"1234"}, b"5678")


def test_reader_validation_errors(tmp_path: Path) -> None:
    slot = FeatureSlot(43, "raw_mean")
    manifest = CacheManifestV3(3, "rev", (slot,), "M45", 2, "bfloat16", {})
    writer = FeatureCacheWriter(tmp_path, manifest, max_shard_bytes=1024)
    writer.write_sample("r0", "f", "s", (1,), (1,), (1,), {"M44": b"1234"}, b"5678")
    writer.close()

    with pytest.raises(ValueError, match="max_open_mmaps"):
        FeatureCacheReader(tmp_path, FeatureSet("v", (slot,)), max_open_mmaps=0)

    # Corrupt index size check.
    bad_idx_dir = tmp_path / "bad_idx"
    bad_idx_dir.mkdir()
    (bad_idx_dir / "manifest.json").write_text((tmp_path / "manifest.json").read_text())
    (bad_idx_dir / "samples.idx").write_bytes(b"short")
    (bad_idx_dir / "samples_meta.jsonl").write_text("")
    with pytest.raises(ValueError, match=r"samples\.idx"):
        FeatureCacheReader(bad_idx_dir, FeatureSet("v", (slot,)))

    # Mismatched index vs metadata count check.
    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    (mismatch_dir / "manifest.json").write_text((tmp_path / "manifest.json").read_text())
    (mismatch_dir / "samples.idx").write_bytes((tmp_path / "samples.idx").read_bytes())
    (mismatch_dir / "samples_meta.jsonl").write_text("\n")
    with pytest.raises(ValueError, match="record count"):
        FeatureCacheReader(mismatch_dir, FeatureSet("v", (slot,)))

    # Corrupt manifest version check.
    bad_ver_dir = tmp_path / "bad_ver"
    bad_ver_dir.mkdir()
    raw_manifest = json.loads((tmp_path / "manifest.json").read_text())
    raw_manifest["version"] = 2
    (bad_ver_dir / "manifest.json").write_text(json.dumps(raw_manifest))
    with pytest.raises(ValueError, match="version"):
        FeatureCacheReader(bad_ver_dir, FeatureSet("v", (slot,)))

    # Unsupported stream_mode in manifest check.
    bad_mode_dir = tmp_path / "bad_mode"
    bad_mode_dir.mkdir()
    bad_mode_manifest = json.loads((tmp_path / "manifest.json").read_text())
    bad_mode_manifest["slots"][0]["stream_mode"] = "unknown_mode"
    (bad_mode_dir / "manifest.json").write_text(json.dumps(bad_mode_manifest))
    with pytest.raises(ValueError, match="stream_mode"):
        FeatureCacheReader(bad_mode_dir, FeatureSet("v", (slot,)))


def test_reader_derives_raw_mean_across_multiple_bf16_chunks(tmp_path: Path) -> None:
    stream_slots = (
        FeatureSlot(44, "stream_0"),
        FeatureSlot(44, "stream_1"),
        FeatureSlot(44, "stream_2"),
        FeatureSlot(44, "stream_3"),
    )
    # 9000 elements spans two full 4096-element chunks plus an 808-element tail chunk.
    hidden_size = 9000
    manifest = CacheManifestV3(
        3,
        "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
        stream_slots,
        "M45",
        hidden_size,
        "bfloat16",
        {"precision": "bf16"},
    )
    s0 = _encode_bf16([1.0] * hidden_size)
    s1 = _encode_bf16([3.0] * hidden_size)
    s2 = _encode_bf16([5.0] * hidden_size)
    s3 = _encode_bf16([7.0] * hidden_size)
    teacher = _encode_bf16([2.0] * hidden_size)

    writer = FeatureCacheWriter(tmp_path, manifest, max_shard_bytes=1_000_000)
    writer.write_sample(
        "r_chunked",
        "code",
        "val",
        (7,),
        (1,),
        (1,),
        {"B45.S0": s0, "B45.S1": s1, "B45.S2": s2, "B45.S3": s3},
        teacher,
    )
    writer.close()

    reader = FeatureCacheReader(
        tmp_path,
        FeatureSet("derived_mean_chunked", (FeatureSlot(44, "raw_mean"),)),
    )
    sample = reader.read_sample(0)
    decoded = _decode_bf16(sample.feature_bytes)
    assert len(decoded) == hidden_size
    assert decoded[0] == 4.0
    assert decoded[4095] == 4.0
    assert decoded[4096] == 4.0
    assert decoded[-1] == 4.0
    assert reader.last_read_slot_count == 4
    reader.close()


def test_reader_rejects_truncated_or_corrupt_shard(tmp_path: Path) -> None:
    slot = FeatureSlot(43, "raw_mean")
    manifest = CacheManifestV3(3, "rev", (slot,), "M45", 2, "bfloat16", {})
    writer = FeatureCacheWriter(tmp_path, manifest, max_shard_bytes=1024)
    writer.write_sample("r0", "f", "s", (1,), (1,), (1,), {"M44": b"1234"}, b"5678")
    writer.close()

    # Case 1: Truncate the shard file by 1 byte -> sample_end > len(mapping).
    shard_path = tmp_path / "shard_00000.bin"
    original_shard = shard_path.read_bytes()
    shard_path.write_bytes(original_shard[:-1])

    reader = FeatureCacheReader(tmp_path, FeatureSet("v", (slot,)))
    with pytest.raises(ValueError, match="Truncated shard"):
        reader.read_sample(0)
    reader.close()

    # Case 2: Restore shard, but corrupt teacher_offset in samples.idx past shard end
    # while keeping meta_offset + sample_nbytes within shard size.
    shard_path.write_bytes(original_shard)
    idx_path = tmp_path / "samples.idx"
    fields = list(struct.unpack("<QIIQQQQQ", idx_path.read_bytes()))
    fields[5] = len(original_shard)  # teacher_offset past shard end
    idx_path.write_bytes(struct.pack("<QIIQQQQQ", *fields))

    corrupt_reader = FeatureCacheReader(tmp_path, FeatureSet("v", (slot,)))
    with pytest.raises(ValueError, match="Truncated or corrupt shard"):
        corrupt_reader.read_sample(0)
    corrupt_reader.close()
