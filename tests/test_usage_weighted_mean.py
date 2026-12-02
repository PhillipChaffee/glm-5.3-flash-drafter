"""Paired stream reductions for the usage-weighted A, G, and B experiment."""

from pathlib import Path

import pytest

from glm_flash_drafter import usage_weighted_mean as usage
from glm_flash_drafter.features import CANONICAL_ARMS, HC_MULT, HIDDEN_SIZE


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
