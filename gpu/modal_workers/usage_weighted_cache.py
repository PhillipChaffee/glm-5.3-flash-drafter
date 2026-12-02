"""Build paired drafter inputs without changing the target teacher or supervision masks."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from glm_flash_drafter.feature_cache import BF16_ELEMENT_BYTES
from glm_flash_drafter.features import HC_MULT, FeatureSet, FeatureSlot
from glm_flash_drafter.usage_weighted_mean import USAGE_SHARES, usage_weighted_mean

if TYPE_CHECKING:
    from glm_flash_drafter.feature_cache import CachedSampleView, FeatureCacheWriter

DECODERS = tuple(USAGE_SHARES)
COMPLETED_STREAMS = FeatureSet(
    "completed_streams", tuple(FeatureSlot(i, "concat4") for i in DECODERS)
)
PAIRED_SLOTS = tuple(
    slot
    for index in DECODERS
    for slot in (FeatureSlot(index, "raw_mean"), FeatureSlot(index, "usage_weighted_mean"))
)


def write_paired_sample(
    sample: CachedSampleView, writer: FeatureCacheWriter, hidden_size: int
) -> None:
    """Write the raw and usage-weighted feature from the same completed state for each layer.

    Args:
        sample: A cache view read with ``COMPLETED_STREAMS`` in its original slot-major layout.
        writer: Destination writer for the sixteen paired slots and unchanged raw teacher.
        hidden_size: Width of each input stream.
    """
    torch = importlib.import_module("torch")
    length = len(sample.token_ids)
    stream_bytes = length * hidden_size * BF16_ELEMENT_BYTES
    if len(sample.feature_bytes) != len(DECODERS) * HC_MULT * stream_bytes:
        message = f"Incomplete completed-stream payload for {sample.record_id}."
        raise ValueError(message)
    data = memoryview(sample.feature_bytes)
    payloads: dict[str, bytes] = {}
    for j, index in enumerate(DECODERS):
        start = j * HC_MULT * stream_bytes
        block = torch.frombuffer(
            bytearray(data[start : start + HC_MULT * stream_bytes]), dtype=torch.bfloat16
        )
        streams = block.reshape(HC_MULT, length, hidden_size).transpose(0, 1)
        raw = streams.mean(dim=-2).contiguous().view(torch.uint16).numpy().tobytes()
        weighted = usage_weighted_mean(streams, index)
        if index == DECODERS[-1] and raw != sample.teacher_bytes:
            message = f"Raw final mean differs from the stored teacher for {sample.record_id}."
            raise ValueError(message)
        payloads[FeatureSlot(index, "raw_mean").slot_id] = raw
        payloads[FeatureSlot(index, "usage_weighted_mean").slot_id] = (
            weighted.contiguous().view(torch.uint16).numpy().tobytes()
        )
    writer.write_sample(
        sample.record_id,
        sample.family,
        sample.split,
        sample.token_ids,
        sample.attention_mask,
        sample.loss_mask,
        payloads,
        sample.teacher_bytes,
    )
