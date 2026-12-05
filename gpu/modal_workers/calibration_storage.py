"""Enforce the pilot's per-shard logical byte limit before writes to the mounted output."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

MAX_SHARD_BYTES = 16 * 2**30
HOST_RESERVE_BYTES = 2**20
# Preserve room for bounded final IDs, the acceptance marker, and a terminal receipt.
_JOURNAL_RESERVE_BYTES = 2**20
# 40,960 IDs take at most 7 UTF-8 bytes each; this also covers native probes and evidence.
_FINAL_SLOT = 320 * 1024
_TERMINAL_TAIL = 256 * 1024
_CLOSING_EVENTS = frozenset(
    {
        "start.json",
        "end.json",
        "error.json",
        "progress.json",
        "enqueued.json",
        "accepted.json",
        "final.json",
        "cutoff.json",
        "storage.json",
        "storage-stop.json",
    }
)


def logical_bytes(root: Path) -> int:
    """Count logical lengths, including prior partial, sparse and unreferenced regular files."""
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


class StorageLimitError(RuntimeError):
    """The next write and its reserves do not fit within the pilot's storage budget."""


@dataclass
class _ShardSpace:
    root: Path
    used: int
    peak: int
    limit: int
    finals: set[Path] = field(default_factory=set)
    reserve_used: bool = False

    def reserve(self, lanes: int) -> int:
        return HOST_RESERVE_BYTES + max(
            _JOURNAL_RESERVE_BYTES, _TERMINAL_TAIL + lanes * _FINAL_SLOT
        )

    def check(self, size: int, reserve: int) -> None:
        if self.used + size + reserve >= self.limit:
            msg = (
                f"Shard has {self.used} logical bytes; write needs {size} and "
                f"{reserve} reserved below {self.limit}."
            )
            raise StorageLimitError(msg)


_CURRENT: ContextVar[_ShardSpace | None] = ContextVar("calibration_shard_space", default=None)


@contextmanager
def bound_shard_writes(root: Path, *, limit: int = MAX_SHARD_BYTES) -> Iterator[None]:
    """Scope accounting to one writer's byte cap; the fixed pilot retains its 16 GiB cap."""
    used = logical_bytes(root)
    token = _CURRENT.set(_ShardSpace(root, used, used, limit))
    try:
        yield
    finally:
        _CURRENT.reset(token)


def _space(path: Path) -> _ShardSpace | None:
    space = _CURRENT.get()
    if space is not None and not path.is_relative_to(space.root):
        msg = f"Worker write outside its shard: {path}"
        raise ValueError(msg)
    return space


def observed_peak_shard_bytes() -> int:
    """Return the current writer's observed logical high-water mark, including JSON staging."""
    space = _CURRENT.get()
    if space is None:
        msg = "No active shard writer."
        raise RuntimeError(msg)
    return space.peak


def claim_final_receipts(paths: Iterable[Path]) -> None:
    """Commit capacity for worst-case terminal evidence for every live lane before enqueue."""
    space = _CURRENT.get()
    if space is None:
        msg = "No active shard writer."
        raise RuntimeError(msg)
    finals = space.finals.union(path / "final.json" for path in paths)
    space.used = logical_bytes(space.root)
    space.check(0, space.reserve(len(finals)))
    space.finals = finals


def lanes_with_terminal_space(wanted: int, *, outstanding: bool) -> int:
    """Shrink a rolling refill near capacity; only open an engine if at least one lane fits."""
    if wanted == 0:
        return 0
    space = _CURRENT.get()
    if space is None:
        msg = "No active shard writer."
        raise RuntimeError(msg)
    current = len(space.finals)
    for count in range(wanted, 0, -1):
        if space.used + space.reserve(current + count) < space.limit:
            return count
    if not outstanding:
        space.check(0, space.reserve(1))
    return 0


def final_used_reserve() -> bool:
    """A true value ends admission after the returned terminal evidence is saved."""
    space = _CURRENT.get()
    return bool(space and space.reserve_used)


@contextmanager
def json_write(path: Path, size: int) -> Iterator[None]:
    """Allow room for both the old and newly staged JSON until the atomic rename."""
    space = _space(path)
    if space is None:
        yield
        return
    lanes = len(space.finals) - int(path in space.finals)
    reserve = space.reserve(lanes)
    if path.name == "final.json":
        if size > _FINAL_SLOT or path not in space.finals:
            msg = "Final exceeds its pre-enqueue reservation or no lane claimed it."
            raise ValueError(msg)
        space.reserve_used |= space.used + size + reserve >= space.limit
    if path.name in _CLOSING_EVENTS:
        reserve = HOST_RESERVE_BYTES + lanes * _FINAL_SLOT
    space.check(size, reserve)
    old = path.stat().st_size if path.exists() else 0
    try:
        yield
    except BaseException:
        space.used = logical_bytes(space.root)
        space.peak = max(space.peak, space.used)
        raise
    else:
        space.peak = max(space.peak, space.used + size)
        space.used += size - old
        space.finals.discard(path)
        if path.name == "cutoff.json":
            space.finals.discard(path.with_name("final.json"))


@contextmanager
def connector_write(path: Path, size: int) -> Iterator[None]:
    """Rescan actual mounted bytes before opening the partial file; include orphaned work."""
    space = _space(path)
    if space is None:
        msg = "A connector copy requires an active shard byte budget."
        raise RuntimeError(msg)
    space.used = logical_bytes(space.root)
    space.peak = max(space.peak, space.used)
    space.check(size, space.reserve(len(space.finals)))
    try:
        yield
    finally:
        space.used += path.stat().st_size if path.exists() else 0
        space.peak = max(space.peak, space.used)
