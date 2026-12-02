"""Fixed stream shares from the overview in glm-5.3-flash-stream-usage-by-layer.md."""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, cast

from glm_flash_drafter.features import HC_MULT

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch import Tensor

type StreamShares = tuple[int, int, int, int]
type StreamCoefficients = tuple[float, float, float, float]

USAGE_SHARES: Mapping[int, StreamShares] = MappingProxyType(
    {
        8: (25, 58, 16, 1),
        17: (3, 8, 61, 29),
        26: (1, 26, 33, 40),
        35: (16, 18, 31, 35),
        41: (26, 42, 18, 14),
        42: (29, 34, 14, 24),
        43: (49, 25, 5, 22),
        44: (24, 34, 10, 32),
    }
)


def stream_coefficients(decoder_index: int) -> StreamCoefficients:
    """Normalize the four rounded usage shares for a zero-indexed target decoder."""
    try:
        shares = USAGE_SHARES[decoder_index]
    except KeyError as exc:
        message = f"No usage shares in this experiment for decoder {decoder_index}."
        raise ValueError(message) from exc
    total = sum(shares)
    s0, s1, s2, s3 = shares
    return s0 / total, s1 / total, s2 / total, s3 / total


def reduce_completed_streams(streams: Tensor, coefficients: StreamCoefficients) -> Tensor:
    """Combine S0 through S3 of a completed decoder output without modifying the input.

    Args:
        streams: Floating-point target states with trailing dimensions (four streams, hidden size).
        coefficients: Four normalized shares in S0 through S3 order.

    Returns:
        One vector per token in the input dtype, after a float32 weighted sum.
    """
    if streams.ndim < 2 or streams.shape[-2] != HC_MULT:  # noqa: PLR2004 - axes are stream and hidden
        message = f"Expected four completed streams on the penultimate axis, got {streams.shape}."
        raise ValueError(message)
    weighted = streams[..., 0, :].float() * coefficients[0]
    for index in range(1, HC_MULT):
        weighted = weighted + streams[..., index, :].float() * coefficients[index]
    return cast("Tensor", weighted.to(dtype=streams.dtype))


def usage_weighted_mean(streams: Tensor, decoder_index: int) -> Tensor:
    """Return the usage-weighted drafter feature after the given zero-indexed decoder.

    Args:
        streams: Completed target residual streams before the ordinary final stream mean.
        decoder_index: Zero-indexed decoder that produced the streams.

    Returns:
        One hidden-size context feature per token.
    """
    return reduce_completed_streams(streams, stream_coefficients(decoder_index))


__all__ = ["USAGE_SHARES", "reduce_completed_streams", "stream_coefficients", "usage_weighted_mean"]
