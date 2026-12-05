"""Authenticate one fixed-clock queue against its frozen price index and host-pinned source."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from operator import attrgetter
from pathlib import Path

from gpu.modal_workers.calibration_contract import (
    GENERATION_RECIPE,
    MAX_PROMPT,
    PILOT_FAMILIES,
    RELEASE,
    SOURCE_REVISION,
    Json,
    Turn,
    canonical,
    check_ids,
    file_sha,
    read_json,
    require,
    sha,
)
from gpu.modal_workers.calibration_queue import Queue, generation_seed
from gpu.modal_workers.native_wave_imports import CAPTURE_RECIPE_SHA256
from gpu.modal_workers.native_wave_inputs import SHARD_TARGET, TRAIN_SHARDS

ESTIMATE_SHA256 = "44b297bdcfc14f7bb0c8f3d1c9fb31c4ddcba54a89ec5196d78680ea686364f0"
APPROVAL_SHA256 = "d19eaf7149615fd571caf88825cc9b1b17d6a94c96e30590bdc3fab0d549f578"
PRIOR_MANIFEST = "4014d64148432b965df126c005f921e69c026bf26560205f765f3612b7a4e990"
WINDOW_SECONDS = 4800
_ESTIMATE = "first-10m-time-limited-estimate.json"


@dataclass(frozen=True)
class FixedClockSource:
    """All new families, including immutable review holds, and this shard's exact limits."""

    queue: Queue
    excluded: frozenset[str]
    prior_positions: int
    byte_limit: int
    function_seconds: int
    window_seconds: int

    @property
    def new_position_target(self) -> int:
        """Return the number of new positions needed after this shard's pilot credit."""
        return SHARD_TARGET - self.prior_positions


def _priced_shard(queue: Path) -> tuple[Json, Json]:
    estimate = queue.with_name("estimate.json")
    if not estimate.exists():
        estimate = Path(__file__).resolve().parents[2] / "docs/research" / _ESTIMATE
    require(file_sha(estimate) == ESTIMATE_SHA256, "Wrong fixed-clock estimate.")
    limits = read_json(estimate)["shards"][queue.stem]
    index = queue.with_name(f"index-{queue.name}")
    require(file_sha(index) == limits["price_index_sha256"], "Wrong fixed-clock price index.")
    scope = read_json(index)
    require(
        scope["train_shard"] == queue.stem and scope["pilot_credit_positions"] == limits["credit"],
        "Wrong priced shard or pilot credit.",
    )
    return limits, scope


def _validate_family(turns: list[Turn], shard: int, local_order: int) -> None:
    opener = turns[0]
    require(
        opener.logical_shard == shard
        and opener.admission_order >= PILOT_FAMILIES
        and opener.shard_admission_order == local_order,
        "Wrong new family admission address.",
    )
    ids = opener.offline_opening_ids
    if not isinstance(ids, list):
        msg = "Missing original opening IDs."
        raise TypeError(msg)
    check_ids(ids, MAX_PROMPT)
    fields = (
        "source",
        "source_row",
        "logical_shard",
        "queue_order",
        "train_order",
        "admission_order",
        "shard_admission_order",
    )
    identity = attrgetter(*fields)
    for ordinal, turn in enumerate(turns):
        numbers = (
            *identity(turn)[1:],
            turn.user_ordinal,
            turn.source_message_index,
            turn.generation_seed,
        )
        require(all(type(n) is int and n >= 0 for n in numbers), "Invalid numeric source address.")
        require(
            identity(turn) == identity(opener)
            and turn.split == "train"
            and turn.domain in {"code", "math", "stem", "chat"}
            and turn.user_ordinal == ordinal
            and turn.source_message_index == 2 * ordinal,
            "Wrong source prefix, ordinal or domain.",
        )
        require(
            turn.user_text_sha256 == sha(turn.user_content.encode())
            and turn.generation_seed == generation_seed(turn.family_id, ordinal)
            and (ordinal == 0 or turn.offline_opening_ids is None),
            "Wrong source text, generation seed or frozen successor IDs.",
        )


def load_fixed_clock_source(queue_path: str, queue_sha256: str) -> FixedClockSource:
    """Reject changed source, split, order, limits or prior credit before opening an engine."""
    supplied = Path(queue_path)
    path = supplied.parent.resolve(strict=True) / supplied.name
    require(path.name in {f"{name}.json" for name in TRAIN_SHARDS}, "Not a wave training shard.")
    require(file_sha(path) == queue_sha256, "Changed fixed-clock queue.")
    body = read_json(path)
    require(sha(canonical(body) + b"\n") == queue_sha256, "Noncanonical fixed-clock queue.")
    limits, scope = _priced_shard(path)
    shard = TRAIN_SHARDS.index(path.stem)
    header = {
        "schema": "batch001-fixed-clock-wave-queue-v1",
        "shard": path.stem,
        "logical_shard": shard,
        "split": "train",
        "release_sha256": RELEASE,
        "source_revision": SOURCE_REVISION,
        "capture_recipe_sha256": CAPTURE_RECIPE_SHA256,
        "generation_recipe_sha256": GENERATION_RECIPE,
        "estimate_sha256": ESTIMATE_SHA256,
        "operator_approval_sha256": APPROVAL_SHA256,
        "prior_manifest_sha256": PRIOR_MANIFEST,
        "prior_positions": limits["credit"],
        "target_positions": SHARD_TARGET,
        "window_seconds": WINDOW_SECONDS,
        "shard_byte_limit": limits["budgeted_volume_bytes_including_in_progress_writes"],
        "function_limit_seconds": limits["maximum_function_seconds"],
        "source_index_sha256": limits["price_index_sha256"],
    }
    require(
        body.keys() == header.keys() | {"excluded_review_turn_ids", "turns"}
        and canonical({k: body[k] for k in header}) == canonical(header),
        "Wrong fixed-clock queue contract or limits.",
    )
    turns = [Turn(**row) for row in body["turns"]]
    families = [list(group) for _, group in groupby(turns, attrgetter("family_id"))]
    ids = [f[0].family_id for f in families]
    excluded = body["excluded_review_turn_ids"]
    require(
        ids == scope["remaining_family_ids_in_admission_order"]
        and set(ids).isdisjoint(scope["already_attempted_family_ids"])
        and len(ids)
        == len(set(ids))
        == len({t.source_row for t in turns})
        == limits["families_remaining"]
        and len(turns) == limits["remaining_candidate_turns"],
        "Changed priced families or turn supply.",
    )
    for local_order, family in enumerate(
        families, start=len(scope["already_attempted_family_ids"])
    ):
        _validate_family(family, shard, local_order)
    require(
        [f[0].admission_order for f in families] == sorted({t.admission_order for t in turns})
        and isinstance(excluded, list)
        and len(excluded) == len(set(excluded))
        and set(excluded) <= {t.turn_id for t in turns},
        "Wrong admission order or immutable review holds.",
    )
    return FixedClockSource(
        Queue(path.stem, queue_sha256, families),
        frozenset(excluded),
        limits["credit"],
        header["shard_byte_limit"],
        header["function_limit_seconds"],
        WINDOW_SECONDS,
    )
