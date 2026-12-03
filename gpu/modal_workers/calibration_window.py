"""Hold a whole family's unfinished work across restarts and stop admitting at a shard target."""

from __future__ import annotations

from dataclasses import dataclass

from gpu.modal_workers.calibration_contract import MAX_OUTPUT


@dataclass(frozen=True)
class FamilyBalance:
    """Verified credit and remaining work for one family in frozen admission order."""

    family_id: str
    retained_positions: int
    remaining_turns: int
    started: bool


def next_families(
    balances: list[FamilyBalance],
    limit: int,
    target: int | None,
    *,
    in_flight: frozenset[str] = frozenset(),
) -> list[str]:
    """Drain admitted families first. Reserve full replies before opening another family.

    A live family consumes one lane and reserves its remaining turns, including
    its current request. At a target, only already admitted families may continue.
    """
    free = limit - len(in_flight)
    if free <= 0:
        return []
    remaining = [b for b in balances if b.remaining_turns]
    admitted = in_flight.union(b.family_id for b in remaining if b.started)
    active = [b for b in remaining if b.family_id in admitted]
    window = [b.family_id for b in active if b.family_id not in in_flight][:free]
    credit = sum(b.retained_positions for b in balances)
    reserved = sum(b.remaining_turns * MAX_OUTPUT for b in active)
    ceiling = float("inf") if target is None else target
    vacancies = free - len(window)
    unopened = [b for b in remaining if b.family_id not in admitted]
    for family in unopened[:vacancies]:
        if credit + reserved >= ceiling:
            break
        window.append(family.family_id)
        reserved += family.remaining_turns * MAX_OUTPUT
    return window
