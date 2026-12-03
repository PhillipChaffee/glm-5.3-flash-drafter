"""Retain sparse raw vLLM probability witnesses aligned to original native teacher rows."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from glm_flash_drafter.features import VOCAB_SIZE
from gpu.modal_workers.calibration_contract import Json, require

if TYPE_CHECKING:
    from collections.abc import Sequence

_TOP_COUNT = 2
_MAX_PROBES = 3
_LOGPROB_EPSILON = 1e-5


def compact_logprobs(logs: Sequence[Any], ids: list[int], prompt_len: int) -> list[Json]:
    """Save first, terminal and first sampled non-top-1 position (when there is one)."""
    require(
        bool(ids) and logs is not None and len(logs) == len(ids), "Missing native raw logprobs."
    )
    offsets = {0, len(ids) - 1}
    for k, chosen in enumerate(ids):
        if logs[k][chosen].rank != 1:
            offsets.add(k)
            break
    probes = []
    for k in sorted(offsets):
        row = {i: {"id": i, "rank": p.rank, "logprob": p.logprob} for i, p in logs[k].items()}
        top = sorted((v for v in row.values() if v["rank"] in (1, 2)), key=lambda v: v["rank"])
        probes.append(
            {"output_offset": k, "row": prompt_len - 1 + k, "chosen": row[ids[k]], "top": top}
        )
    validate_probes(probes, ids, prompt_len)
    return probes


def _token(item: Json) -> None:
    require(
        type(item["id"]) is int
        and 0 <= item["id"] < VOCAB_SIZE
        and type(item["rank"]) is int
        and 1 <= item["rank"] <= VOCAB_SIZE,
        "Invalid raw logprob token or rank.",
    )
    value = item["logprob"]
    require(
        type(value) in (float, int) and math.isfinite(value) and value <= _LOGPROB_EPSILON,
        "Invalid raw log probability.",
    )


def validate_probes(probes: list[Json], ids: list[int], prompt_len: int) -> None:
    """Check selected offsets, predictive row alignment, top ranks, and original sampled IDs."""
    offsets = [p["output_offset"] for p in probes]
    require(
        len(probes) <= _MAX_PROBES
        and offsets == sorted(set(offsets))
        and {0, len(ids) - 1} <= set(offsets),
        "Missing or repeated raw logprob offsets.",
    )
    for p in probes:
        k, chosen, top = p["output_offset"], p["chosen"], p["top"]
        require(
            type(k) is int and 0 <= k < len(ids) and p["row"] == prompt_len - 1 + k,
            "Raw logprob row does not predict its current output token.",
        )
        require(
            [x["rank"] for x in top] == [1, 2] and top[0]["id"] != top[1]["id"],
            "Expected distinct top two native probabilities.",
        )
        for item in [chosen, *top]:
            _token(item)
        require(
            chosen["id"] == ids[k] and top[0]["logprob"] >= top[1]["logprob"],
            "Raw logprob evidence differs.",
        )
        if chosen["rank"] <= _TOP_COUNT:
            require(chosen == top[chosen["rank"] - 1], "Sampled top-k evidence differs.")
        else:
            require(
                chosen["id"] not in (top[0]["id"], top[1]["id"])
                and chosen["logprob"] <= top[1]["logprob"] + _LOGPROB_EPSILON,
                "Sampled rank contradicts top two.",
            )
        require(k in (0, len(ids) - 1) or chosen["rank"] > 1, "Unexpected extra greedy probe.")
