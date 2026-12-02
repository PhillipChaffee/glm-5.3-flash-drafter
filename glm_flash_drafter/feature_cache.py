"""v3 named-slot sharded feature cache, view selector, and byte-budget queue."""

import json
import mmap
import struct
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

from glm_flash_drafter.features import HIDDEN_SIZE, FeatureSet, FeatureSlot, StreamMode

BF16_ELEMENT_BYTES = 2
BF16_VECTOR_BYTES = HIDDEN_SIZE * BF16_ELEMENT_BYTES
TOKEN_META_BYTES_PER_POS = 6
_INDEX_STRUCT = struct.Struct("<QIIQQQQQ")
INDEX_RECORD_BYTES = _INDEX_STRUCT.size

_CACHE_MANIFEST_VERSION = 3
_SUPPORTED_DTYPE = "bfloat16"
_STREAM_COUNT = 4
_BF16_SHIFT = 16
_BF16_EXP_MASK = 0x7F800000
_BF16_RNE_BIAS = 0x7FFF
_BF16_MEAN_CHUNK_ELEMENTS = 4096
_MANIFEST_FILENAME = "manifest.json"
_INDEX_FILENAME = "samples.idx"
_META_FILENAME = "samples_meta.jsonl"

_VALID_STREAM_MODES: dict[str, StreamMode] = {
    "raw_mean": "raw_mean",
    "usage_weighted_mean": "usage_weighted_mean",
    "stream_0": "stream_0",
    "stream_1": "stream_1",
    "stream_2": "stream_2",
    "stream_3": "stream_3",
    "concat4": "concat4",
}


def compute_payload_bytes(num_positions: int, num_vectors: int, num_samples: int = 0) -> int:
    """Compute exact serialized byte size for cached feature payloads and index records.

    Args:
        num_positions: Total token positions stored across samples.
        num_vectors: Number of bfloat16 hidden-size vectors stored per token position.
        num_samples: Number of sample index records included in the total.

    Returns:
        Total payload size in bytes.
    """
    if num_positions < 0 or num_vectors < 0 or num_samples < 0:
        message = "num_positions, num_vectors, and num_samples must be non-negative."
        raise ValueError(message)
    per_position_bytes = num_vectors * BF16_VECTOR_BYTES + TOKEN_META_BYTES_PER_POS
    return num_positions * per_position_bytes + num_samples * INDEX_RECORD_BYTES


class ByteBudgetQueue:
    """FIFO byte queue enforcing a strict upper bound on total queued payload bytes."""

    def __init__(self, max_bytes: int) -> None:
        """Initialize the queue with a positive byte capacity."""
        if max_bytes <= 0:
            message = f"max_bytes must be positive, got {max_bytes}."
            raise ValueError(message)
        self._max_bytes = max_bytes
        self._items: deque[bytes] = deque()
        self._queued_bytes = 0

    @property
    def queued_bytes(self) -> int:
        """Return the total number of bytes currently held in the queue."""
        return self._queued_bytes

    def try_push(self, payload: bytes) -> bool:
        """Enqueue payload when it fits within max_bytes, returning whether it was accepted."""
        payload_size = len(payload)
        if self._queued_bytes + payload_size > self._max_bytes:
            return False
        self._items.append(payload)
        self._queued_bytes += payload_size
        return True

    def pop(self) -> bytes:
        """Pop and return the oldest queued payload."""
        if not self._items:
            message = "Cannot pop from an empty ByteBudgetQueue."
            raise IndexError(message)
        payload = self._items.popleft()
        self._queued_bytes -= len(payload)
        return payload


@dataclass(frozen=True)
class CacheManifestV3:
    """Schema manifest describing a v3 named-slot sharded feature cache.

    Attributes:
        version: Cache format version; must be 3.
        target_revision: Pinned target model revision identifier.
        slots: Ordered feature slots persisted in each sample record.
        teacher_slot_id: Canonical slot identifier for the teacher state payload.
        hidden_size: Hidden dimension of each stored vector.
        dtype: Element storage dtype identifier (currently ``"bfloat16"``).
        metadata: Arbitrary string key-value provenance metadata.
    """

    version: int
    target_revision: str
    slots: tuple[FeatureSlot, ...]
    teacher_slot_id: str
    hidden_size: int
    dtype: str
    metadata: dict[str, str]

    def __post_init__(self) -> None:
        """Validate manifest invariants."""
        if self.version != _CACHE_MANIFEST_VERSION:
            message = (
                f"CacheManifestV3 version must be {_CACHE_MANIFEST_VERSION}, got {self.version}."
            )
            raise ValueError(message)
        if not self.target_revision:
            message = "target_revision must be non-empty."
            raise ValueError(message)
        if not self.slots:
            message = "slots must be non-empty."
            raise ValueError(message)
        slot_ids = [slot.slot_id for slot in self.slots]
        if len(set(slot_ids)) != len(slot_ids):
            message = "slots must not contain duplicate slot_id entries."
            raise ValueError(message)
        if not self.teacher_slot_id:
            message = "teacher_slot_id must be non-empty."
            raise ValueError(message)
        if self.hidden_size <= 0:
            message = f"hidden_size must be positive, got {self.hidden_size}."
            raise ValueError(message)
        if self.dtype != _SUPPORTED_DTYPE:
            message = f"Unsupported dtype {self.dtype!r}; expected {_SUPPORTED_DTYPE!r}."
            raise ValueError(message)


@dataclass(frozen=True)
class CachedSampleView:
    """Materialized sample view containing requested feature bytes and teacher state.

    Attributes:
        sample_index: Zero-based sequential sample index in the cache.
        record_id: Source dataset record identifier.
        family: Dataset family label.
        split: Dataset split label.
        token_ids: Token identifiers for the sample sequence.
        attention_mask: Attention mask flags per token position.
        loss_mask: Supervision loss mask flags per token position.
        feature_bytes: Concatenated raw feature bytes in the requested view slot order.
        teacher_bytes: Raw teacher state bytes for the sample sequence.
    """

    sample_index: int
    record_id: str
    family: str
    split: str
    token_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    loss_mask: tuple[int, ...]
    feature_bytes: bytes
    teacher_bytes: bytes


@dataclass(frozen=True)
class _IndexRecord:
    sample_index: int
    shard_id: int
    seq_len: int
    meta_offset: int
    slots_offset: int
    teacher_offset: int
    teacher_nbytes: int
    sample_nbytes: int


@dataclass(frozen=True)
class _SampleMeta:
    record_id: str
    family: str
    split: str


@dataclass(frozen=True)
class _SlotReadPlan:
    stored_indices: tuple[int, ...]
    mode: Literal["direct", "derive_mean", "derive_concat"]


def _shard_path(root_dir: Path, shard_id: int) -> Path:
    return root_dir / f"shard_{shard_id:05d}.bin"


def _serialize_manifest(manifest: CacheManifestV3) -> str:
    payload = {
        "version": manifest.version,
        "target_revision": manifest.target_revision,
        "slots": [
            {
                "decoder_index": slot.decoder_index,
                "stream_mode": slot.stream_mode,
                "normalization": slot.normalization,
            }
            for slot in manifest.slots
        ],
        "teacher_slot_id": manifest.teacher_slot_id,
        "hidden_size": manifest.hidden_size,
        "dtype": manifest.dtype,
        "metadata": dict(manifest.metadata),
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def _deserialize_manifest(raw_text: str) -> CacheManifestV3:
    data = json.loads(raw_text)
    slots: list[FeatureSlot] = []
    for entry in data["slots"]:
        mode_key = str(entry["stream_mode"])
        if mode_key not in _VALID_STREAM_MODES:
            message = f"Unsupported stream_mode {mode_key!r} in manifest."
            raise ValueError(message)
        slots.append(
            FeatureSlot(
                decoder_index=int(entry["decoder_index"]),
                stream_mode=_VALID_STREAM_MODES[mode_key],
                normalization=str(entry["normalization"]),
            )
        )
    metadata = {str(key): str(val) for key, val in data["metadata"].items()}
    return CacheManifestV3(
        version=int(data["version"]),
        target_revision=str(data["target_revision"]),
        slots=tuple(slots),
        teacher_slot_id=str(data["teacher_slot_id"]),
        hidden_size=int(data["hidden_size"]),
        dtype=str(data["dtype"]),
        metadata=metadata,
    )


def _bf16_bytes_to_floats(data: memoryview) -> list[float]:
    count = len(data) // BF16_ELEMENT_BYTES
    words = struct.unpack(f"<{count}H", data)
    packed_f32 = struct.pack(f"<{count}I", *(word << _BF16_SHIFT for word in words))
    return list(struct.unpack(f"<{count}f", packed_f32))


def _floats_to_bf16_bytes(values: Sequence[float]) -> bytes:
    count = len(values)
    packed_f32 = struct.pack(f"<{count}f", *values)
    bits_seq = struct.unpack(f"<{count}I", packed_f32)
    words: list[int] = []
    for bits in bits_seq:
        if (bits & _BF16_EXP_MASK) == _BF16_EXP_MASK:
            words.append(bits >> _BF16_SHIFT)
        else:
            bias = _BF16_RNE_BIAS + ((bits >> _BF16_SHIFT) & 1)
            words.append((bits + bias) >> _BF16_SHIFT)
    return struct.pack(f"<{count}H", *words)


def _derive_bf16_stream_mean(
    stream_payloads: Sequence[bytes],
    chunk_elements: int = _BF16_MEAN_CHUNK_ELEMENTS,
) -> bytes:
    views = [memoryview(payload) for payload in stream_payloads]
    total_bytes = len(views[0])
    chunk_bytes = chunk_elements * BF16_ELEMENT_BYTES
    inv_count = 1.0 / len(views)
    out = bytearray(total_bytes)
    for offset in range(0, total_bytes, chunk_bytes):
        end = min(offset + chunk_bytes, total_bytes)
        decoded = [_bf16_bytes_to_floats(view[offset:end]) for view in views]
        means = [sum(elements) * inv_count for elements in zip(*decoded, strict=True)]
        out[offset:end] = _floats_to_bf16_bytes(means)
    return bytes(out)


def _pack_token_metadata(
    token_ids: Sequence[int],
    attention_mask: Sequence[int],
    loss_mask: Sequence[int],
) -> bytes:
    seq_len = len(token_ids)
    return struct.pack(
        f"<{seq_len}i{seq_len}B{seq_len}B",
        *token_ids,
        *attention_mask,
        *loss_mask,
    )


def _unpack_token_metadata(
    raw: bytes,
    seq_len: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    unpacked = struct.unpack(f"<{seq_len}i{seq_len}B{seq_len}B", raw)
    token_ids = unpacked[:seq_len]
    attention_mask = unpacked[seq_len : 2 * seq_len]
    loss_mask = unpacked[2 * seq_len :]
    return token_ids, attention_mask, loss_mask


class FeatureCacheWriter:
    """Writes slot-major binary feature shards, binary index records, and JSON metadata."""

    def __init__(
        self,
        root_dir: Path,
        manifest: CacheManifestV3,
        max_shard_bytes: int,
    ) -> None:
        """Open a new v3 feature cache directory for sequential sample writes.

        Args:
            root_dir: Target directory where manifest, index, metadata, and shards are written.
            manifest: Validated v3 cache manifest specifying stored slots and dimensions.
            max_shard_bytes: Target maximum shard size in bytes; an oversized single sample is
                flushed cleanly as its own shard.
        """
        if max_shard_bytes <= 0:
            message = f"max_shard_bytes must be positive, got {max_shard_bytes}."
            raise ValueError(message)
        self._root_dir = Path(root_dir)
        self._root_dir.mkdir(parents=True, exist_ok=True)
        self._manifest = manifest
        self._max_shard_bytes = max_shard_bytes
        self._sample_count = 0
        self._shard_id = 0
        self._current_shard_size = 0
        self._shard_file: BinaryIO | None = None
        self._index_file = (self._root_dir / _INDEX_FILENAME).open("wb")
        self._meta_file = (self._root_dir / _META_FILENAME).open("w", encoding="utf-8")
        self._closed = False

    def _validate_sample(
        self,
        token_ids: Sequence[int],
        attention_mask: Sequence[int],
        loss_mask: Sequence[int],
        slot_payloads: Mapping[str, bytes],
        teacher_bytes: bytes,
    ) -> list[bytes]:
        seq_len = len(token_ids)
        if seq_len == 0:
            message = "token_ids must be non-empty."
            raise ValueError(message)
        if len(attention_mask) != seq_len or len(loss_mask) != seq_len:
            message = "token_ids, attention_mask, and loss_mask must have the same length."
            raise ValueError(message)
        unit_bytes = seq_len * self._manifest.hidden_size * BF16_ELEMENT_BYTES
        ordered_payloads: list[bytes] = []
        for slot in self._manifest.slots:
            if slot.slot_id not in slot_payloads:
                message = f"Missing required slot payload {slot.slot_id!r}."
                raise ValueError(message)
            payload = slot_payloads[slot.slot_id]
            expected_bytes = unit_bytes * slot.width_units
            if len(payload) != expected_bytes:
                message = (
                    f"Slot {slot.slot_id!r} expected {expected_bytes} bytes, got {len(payload)}."
                )
                raise ValueError(message)
            ordered_payloads.append(payload)
        if len(teacher_bytes) != unit_bytes:
            message = f"teacher_bytes expected {unit_bytes} bytes, got {len(teacher_bytes)}."
            raise ValueError(message)
        return ordered_payloads

    def _close_active_shard(self) -> None:
        if self._shard_file is not None:
            self._shard_file.close()
            self._shard_file = None
            self._shard_id += 1
            self._current_shard_size = 0

    def _ensure_shard_open(self) -> BinaryIO:
        if self._shard_file is None:
            self._shard_file = _shard_path(self._root_dir, self._shard_id).open("wb")
        return self._shard_file

    def write_sample(  # noqa: PLR0913, PLR0917
        self,
        record_id: str,
        family: str,
        split: str,
        token_ids: Sequence[int],
        attention_mask: Sequence[int],
        loss_mask: Sequence[int],
        slot_payloads: Mapping[str, bytes],
        teacher_bytes: bytes,
    ) -> None:
        """Append one sample in slot-major layout, rolling shards cleanly on size boundaries.

        Args:
            record_id: Source record identifier stored in JSONL metadata.
            family: Dataset family name stored in JSONL metadata.
            split: Dataset split name stored in JSONL metadata.
            token_ids: Sequence of token identifiers.
            attention_mask: Per-position attention mask flags.
            loss_mask: Per-position loss mask flags.
            slot_payloads: Mapping from canonical slot ID to raw slot payload bytes.
            teacher_bytes: Raw teacher state bytes for the sequence.
        """
        if self._closed:
            message = "Cannot write to a closed FeatureCacheWriter."
            raise RuntimeError(message)
        ordered_payloads = self._validate_sample(
            token_ids,
            attention_mask,
            loss_mask,
            slot_payloads,
            teacher_bytes,
        )
        meta_bytes = _pack_token_metadata(token_ids, attention_mask, loss_mask)
        slots_nbytes = sum(len(payload) for payload in ordered_payloads)
        sample_nbytes = len(meta_bytes) + slots_nbytes + len(teacher_bytes)

        if self._current_shard_size > 0 and (
            self._current_shard_size + sample_nbytes > self._max_shard_bytes
        ):
            self._close_active_shard()

        shard_file = self._ensure_shard_open()
        meta_offset = self._current_shard_size
        slots_offset = meta_offset + len(meta_bytes)
        teacher_offset = slots_offset + slots_nbytes

        shard_file.write(meta_bytes)
        for payload in ordered_payloads:
            shard_file.write(payload)
        shard_file.write(teacher_bytes)

        index_bytes = _INDEX_STRUCT.pack(
            self._sample_count,
            self._shard_id,
            len(token_ids),
            meta_offset,
            slots_offset,
            teacher_offset,
            len(teacher_bytes),
            sample_nbytes,
        )
        self._index_file.write(index_bytes)
        meta_line = json.dumps(
            {
                "sample_index": self._sample_count,
                "record_id": record_id,
                "family": family,
                "split": split,
            },
            sort_keys=True,
        )
        self._meta_file.write(f"{meta_line}\n")

        self._sample_count += 1
        self._current_shard_size += sample_nbytes
        if self._current_shard_size >= self._max_shard_bytes:
            self._close_active_shard()

    def close(self) -> None:
        """Flush and close open shard, index, and metadata handles and write manifest.json."""
        if self._closed:
            return
        self._close_active_shard()
        self._index_file.close()
        self._meta_file.close()
        (self._root_dir / _MANIFEST_FILENAME).write_text(
            _serialize_manifest(self._manifest),
            encoding="utf-8",
        )
        self._closed = True


def _derive_stream_plan(
    requested: FeatureSlot,
    index_by_id: Mapping[str, int],
    norm_by_id: Mapping[str, str],
) -> _SlotReadPlan | None:
    if requested.stream_mode not in ("raw_mean", "concat4"):
        return None
    stream_ids = tuple(
        f"B{requested.boundary_index}.S{stream_idx}" for stream_idx in range(_STREAM_COUNT)
    )
    if not all(
        sid in index_by_id and norm_by_id[sid] == requested.normalization for sid in stream_ids
    ):
        return None
    mode: Literal["derive_mean", "derive_concat"] = (
        "derive_mean" if requested.stream_mode == "raw_mean" else "derive_concat"
    )
    return _SlotReadPlan(tuple(index_by_id[sid] for sid in stream_ids), mode)


def _resolve_single_slot_plan(
    requested: FeatureSlot,
    index_by_id: Mapping[str, int],
    norm_by_id: Mapping[str, str],
) -> _SlotReadPlan:
    if (
        requested.slot_id in index_by_id
        and norm_by_id[requested.slot_id] == requested.normalization
    ):
        return _SlotReadPlan((index_by_id[requested.slot_id],), "direct")
    derived = _derive_stream_plan(requested, index_by_id, norm_by_id)
    if derived is not None:
        return derived
    message = f"Cache is missing required slot {requested.slot_id!r}."
    raise ValueError(message)


def _build_slot_plans(
    manifest: CacheManifestV3,
    feature_view: FeatureSet,
) -> tuple[_SlotReadPlan, ...]:
    index_by_id = {slot.slot_id: idx for idx, slot in enumerate(manifest.slots)}
    norm_by_id = {slot.slot_id: slot.normalization for slot in manifest.slots}
    return tuple(
        _resolve_single_slot_plan(requested, index_by_id, norm_by_id)
        for requested in feature_view.slots
    )


def _load_index_records(index_path: Path) -> tuple[_IndexRecord, ...]:
    raw_index = index_path.read_bytes()
    if len(raw_index) % INDEX_RECORD_BYTES != 0:
        message = (
            f"Corrupt {_INDEX_FILENAME}: size {len(raw_index)} "
            f"is not a multiple of {INDEX_RECORD_BYTES}."
        )
        raise ValueError(message)
    records = [_IndexRecord(*fields) for fields in _INDEX_STRUCT.iter_unpack(raw_index)]
    return tuple(records)


def _load_sample_metadata(meta_path: Path) -> tuple[_SampleMeta, ...]:
    entries: list[_SampleMeta] = []
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        parsed = json.loads(line)
        entries.append(
            _SampleMeta(
                record_id=str(parsed["record_id"]),
                family=str(parsed["family"]),
                split=str(parsed["split"]),
            )
        )
    return tuple(entries)


def _slice_shard(mapping: mmap.mmap, start: int, end: int, label: str) -> bytes:
    if end > len(mapping):
        message = (
            f"Truncated or corrupt shard while reading {label}: "
            f"range [{start}, {end}) exceeds shard size {len(mapping)}."
        )
        raise ValueError(message)
    return mapping[start:end]


class FeatureCacheReader:
    """Reads selected feature views from a v3 sharded cache via a bounded LRU mmap pool."""

    def __init__(
        self,
        root_dir: Path,
        feature_view: FeatureSet,
        max_open_mmaps: int = 4,
    ) -> None:
        """Open a v3 feature cache and validate that all requested view slots are available.

        Args:
            root_dir: Directory containing ``manifest.json``, ``samples.idx``, metadata, and shards.
            feature_view: Ordered feature set selecting which slots to materialize per sample.
            max_open_mmaps: Maximum number of shard memory mappings kept open concurrently.
        """
        if max_open_mmaps <= 0:
            message = f"max_open_mmaps must be positive, got {max_open_mmaps}."
            raise ValueError(message)
        self._root_dir = Path(root_dir)
        self._manifest = _deserialize_manifest(
            (self._root_dir / _MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        self._slot_plans = _build_slot_plans(self._manifest, feature_view)
        self._index = _load_index_records(self._root_dir / _INDEX_FILENAME)
        self._metadata = _load_sample_metadata(self._root_dir / _META_FILENAME)
        if len(self._index) != len(self._metadata):
            message = "samples.idx record count does not match samples_meta.jsonl."
            raise ValueError(message)

        prefix_units: list[int] = []
        running_units = 0
        for slot in self._manifest.slots:
            prefix_units.append(running_units)
            running_units += slot.width_units
        self._slot_prefix_units = tuple(prefix_units)

        self._max_open_mmaps = max_open_mmaps
        self._mmap_pool: OrderedDict[int, tuple[BinaryIO, mmap.mmap]] = OrderedDict()
        self._last_read_slot_count = 0

    @property
    def last_read_slot_count(self) -> int:
        """Return the number of stored slot slices read by the most recent read_sample call."""
        return self._last_read_slot_count

    def _get_shard_mmap(self, shard_id: int) -> mmap.mmap:
        cached = self._mmap_pool.get(shard_id)
        if cached is not None:
            self._mmap_pool.move_to_end(shard_id)
            return cached[1]
        if len(self._mmap_pool) >= self._max_open_mmaps:
            _, (evicted_file, evicted_mmap) = self._mmap_pool.popitem(last=False)
            evicted_mmap.close()
            evicted_file.close()
        shard_file = _shard_path(self._root_dir, shard_id).open("rb")
        mapping = mmap.mmap(shard_file.fileno(), 0, access=mmap.ACCESS_READ)
        self._mmap_pool[shard_id] = (shard_file, mapping)
        return mapping

    def _read_stored_slot(
        self,
        mapping: mmap.mmap,
        record: _IndexRecord,
        stored_index: int,
    ) -> bytes:
        unit_bytes = record.seq_len * self._manifest.hidden_size * BF16_ELEMENT_BYTES
        start = record.slots_offset + self._slot_prefix_units[stored_index] * unit_bytes
        width_units = self._manifest.slots[stored_index].width_units
        slot_id = self._manifest.slots[stored_index].slot_id
        return _slice_shard(mapping, start, start + width_units * unit_bytes, f"slot {slot_id}")

    def read_sample(self, sample_index: int) -> CachedSampleView:
        """Read only the requested feature slot slices and teacher state for one sample.

        Args:
            sample_index: Zero-based sequential sample index.

        Returns:
            Materialized sample view with concatenated feature bytes and teacher bytes.
        """
        if not 0 <= sample_index < len(self._index):
            message = f"sample_index {sample_index} out of range for {len(self._index)} samples."
            raise IndexError(message)
        record = self._index[sample_index]
        meta = self._metadata[sample_index]
        mapping = self._get_shard_mmap(record.shard_id)

        sample_end = record.meta_offset + record.sample_nbytes
        if sample_end > len(mapping):
            message = (
                f"Truncated shard {record.shard_id} for sample {sample_index}: "
                f"expected at least {sample_end} bytes, got {len(mapping)}."
            )
            raise ValueError(message)

        meta_end = record.meta_offset + record.seq_len * TOKEN_META_BYTES_PER_POS
        token_ids, attention_mask, loss_mask = _unpack_token_metadata(
            _slice_shard(mapping, record.meta_offset, meta_end, "token metadata"),
            record.seq_len,
        )

        chunks: list[bytes] = []
        slots_read = 0
        for plan in self._slot_plans:
            raw_parts = [
                self._read_stored_slot(mapping, record, stored_idx)
                for stored_idx in plan.stored_indices
            ]
            slots_read += len(raw_parts)
            if plan.mode == "derive_mean":
                chunks.append(_derive_bf16_stream_mean(raw_parts))
            else:
                chunks.extend(raw_parts)

        self._last_read_slot_count = slots_read
        teacher_end = record.teacher_offset + record.teacher_nbytes
        teacher_bytes = _slice_shard(
            mapping,
            record.teacher_offset,
            teacher_end,
            "teacher_bytes",
        )

        return CachedSampleView(
            sample_index=record.sample_index,
            record_id=meta.record_id,
            family=meta.family,
            split=meta.split,
            token_ids=token_ids,
            attention_mask=attention_mask,
            loss_mask=loss_mask,
            feature_bytes=b"".join(chunks),
            teacher_bytes=teacher_bytes,
        )

    def close(self) -> None:
        """Close all memory mappings and underlying shard file handles."""
        while self._mmap_pool:
            _, (shard_file, mapping) = self._mmap_pool.popitem(last=False)
            mapping.close()
            shard_file.close()


__all__ = [
    "BF16_ELEMENT_BYTES",
    "BF16_VECTOR_BYTES",
    "INDEX_RECORD_BYTES",
    "TOKEN_META_BYTES_PER_POS",
    "ByteBudgetQueue",
    "CacheManifestV3",
    "CachedSampleView",
    "FeatureCacheReader",
    "FeatureCacheWriter",
    "compute_payload_bytes",
]
