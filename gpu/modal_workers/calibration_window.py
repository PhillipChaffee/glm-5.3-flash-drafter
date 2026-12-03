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


def next_families(balances: list[FamilyBalance], limit: int, target: int | None) -> list[str]:
    """Drain admitted families first. Reserve full replies before opening another family.

    Recompute from the journal after every batch or restart. At a target, only already
    started families can continue. A zero-turn balance represents a settled branch.
    """
    remaining = [b for b in balances if b.remaining_turns]
    active = [b for b in remaining if b.started]
    window = [b.family_id for b in active[:limit]]
    credit = sum(b.retained_positions for b in balances)
    reserved = sum(b.remaining_turns * MAX_OUTPUT for b in active)
    ceiling = float("inf") if target is None else target
    for family in (b for b in remaining if not b.started):
        if len(window) == limit or credit + reserved >= ceiling:
            break
        window.append(family.family_id)
        reserved += family.remaining_turns * MAX_OUTPUT
    return window
