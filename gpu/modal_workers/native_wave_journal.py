"""Authenticate a local wave run and replay its journal on top of the immutable pilot prefix."""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from gpu.modal_workers.calibration_capture import _Family
from gpu.modal_workers.calibration_contract import (
    MAX_CONCURRENT_FAMILIES,
    Json,
    canonical,
    capture_id,
    capture_recipe,
    file_sha,
    put_json,
    read_json,
    require,
    sha,
)
from gpu.modal_workers.calibration_history import Prompt, Renderer
from gpu.modal_workers.calibration_journal import entries, turn_path
from gpu.modal_workers.calibration_queue import Queue
from gpu.modal_workers.calibration_readback import REFERENCE_ASSETS, VerifiedShards
from gpu.modal_workers.calibration_receipts import reconcile_receipts
from gpu.modal_workers.calibration_state import Shard
from gpu.modal_workers.calibration_storage import (
    HOST_RESERVE_BYTES,
    bound_shard_writes,
    logical_bytes,
)
from gpu.modal_workers.calibration_window import next_families
from gpu.modal_workers.native_wave_imports import (
    CAPTURE_RECIPE_SHA256,
    PilotShard,
    read_verified_pilot,
    verified_pilot_queues,
)
from gpu.modal_workers.native_wave_inputs import (
    SHARD_TARGET,
    TRAIN_SHARDS,
    UNION_SCHEMA,
    WaveFamily,
    WaveShard,
    load_wave_shard,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from gpu.modal_workers.calibration_contract import Turn

_UUID4 = 4


def disjoint_roots(first: Path, second: Path) -> bool:
    """Return whether neither resolved directory contains the other."""
    a, b = first.resolve(), second.resolve()
    return not a.is_relative_to(b) and not b.is_relative_to(a)


def capture_tree_sha256(root: Path) -> str:
    """Bind a quiescent origin, including tensors, terminal barriers and empty directory claims."""
    root = root.resolve(strict=True)
    entries_by_path = {}
    for p in root.rglob("*"):
        require(not p.is_symlink(), f"Aliased capture entry: {p}")
        entries_by_path[p.relative_to(root).as_posix()] = None if p.is_dir() else file_sha(p)
    return sha(canonical(entries_by_path))


def verify_union_origins(
    binding: Json, roots: Sequence[Path], queues: Path, shards: list[WaveShard]
) -> None:
    """Recheck the immutable inputs under the stage receipt without claiming a writer root."""
    turns = {t.turn_id: t for s in shards for f in s.families for t in f.turns}
    verified_pilot_queues(queues, turns)
    ids = {capture_id(p.resolve(strict=True)): p for p in roots}
    pinned = binding["capture_tree_sha256"]
    require(
        binding["capture_ids"].keys() == {"v2", "tail"}
        and len(ids) == len(roots) == len(pinned) == len(binding["capture_ids"])
        and set(ids) == set(binding["capture_ids"].values()) == set(pinned),
        "Expected both distinct pilot origins.",
    )
    require(
        all(capture_tree_sha256(p) == pinned[uid] for uid, p in ids.items()),
        "Pilot origin differs from the independently verified union.",
    )


@contextmanager
def lock_root(path: Path, *, write: bool) -> Iterator[None]:
    """Hold a local filesystem lock until the writer or snapshot reader releases its directory."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, (fcntl.LOCK_EX if write else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


@dataclass(frozen=True)
class WaveRun:
    """Independently pinned inputs and immutable limits for a separate, externally named wave."""

    inputs: Path
    receipt_sha256: str
    pilot_queues: Path
    pilot_roots: tuple[Path, ...]
    wave_id: str
    shard_byte_limit: int
    registry: Path
    target_positions: int = SHARD_TARGET

    def protect_sources(self, output: Path) -> None:
        """Refuse to use an input or origin tree as scratch or output."""
        require(
            all(
                disjoint_roots(output, p)
                for p in (self.inputs, self.pilot_queues, *self.pilot_roots)
            ),
            "Wave output overlaps its inputs or pilot origin.",
        )
        require(disjoint_roots(output, self.registry), "Output overlaps the coordinator registry.")

    def authenticate(self) -> list[WaveShard]:
        """Reload the pinned shard files and independently reproduce the imported pilot evidence."""
        run_id = UUID(self.wave_id)
        require(
            run_id.version == _UUID4 and str(run_id) == self.wave_id,
            "Expected a canonical wave UUID4.",
        )
        require(
            type(self.target_positions) is int
            and 0 < self.target_positions <= SHARD_TARGET
            and type(self.shard_byte_limit) is int
            and self.shard_byte_limit > HOST_RESERVE_BYTES,
            "Invalid whole-family target or shard byte limit.",
        )
        shards = [
            load_wave_shard(self.inputs, i, receipt_sha256=self.receipt_sha256)
            for i in range(len(TRAIN_SHARDS))
        ]
        receipt = self.inputs.resolve(strict=True) / "wave-inputs.json"
        require(file_sha(receipt) == self.receipt_sha256, "Changed wave input receipt.")
        body = read_json(receipt)
        require(
            all(
                disjoint_roots(self.registry, p)
                for p in (self.inputs, self.pilot_queues, *self.pilot_roots)
            ),
            "Coordinator registry overlaps a frozen source.",
        )
        if body["schema"] == UNION_SCHEMA:
            binding = body["pilot_union"]
            require(
                self.wave_id not in binding["capture_ids"].values(), "Wave UUID is a pilot origin."
            )
            verify_union_origins(binding, self.pilot_roots, self.pilot_queues, shards)
            return shards
        pilot_id = body["pilot_capture_id"]
        require(self.wave_id != pilot_id, "Wave and pilot must have distinct capture IDs.")
        turns = {t.turn_id: t for s in shards for f in s.families for t in f.turns}
        verified = read_verified_pilot(
            self.pilot_queues, self.pilot_roots, turns, expected_capture_id=pilot_id
        )
        require(
            all(s.pilot == verified.shards.get(s.name) for s in shards),
            "Pilot snapshot differs from the pinned handoff.",
        )
        return shards

    def identity(self) -> Json:
        """Return the wave identity shared by all its roots, separate from any pilot owner."""
        return {
            "schema": "native-wave-run-v1",
            "dispatch_authorized": False,
            "capture_id": self.wave_id,
            "handoff_sha256": self.receipt_sha256,
            "capture_recipe_sha256": CAPTURE_RECIPE_SHA256,
            "target_positions": self.target_positions,
            "shard_byte_limit": self.shard_byte_limit,
        }

    def claim(self, name: str, root: Path) -> Path:
        """Bind one logical shard to one local writer root across all invocations of this run."""
        registry = self.registry.resolve() / self.wave_id
        registry.mkdir(parents=True, exist_ok=True)
        with lock_root(registry, write=True):
            put_json(registry / "wave-run.json", self.identity())
            path = registry / f"{name}.json"
            owner = {**self.identity(), "shard": name, "writer_root": str(root)}
            if path.exists():
                require(read_json(path) == owner, "Wave shard already has a different writer root.")
                require(
                    (root / "wave-run.json").is_file(), "Previously claimed wave root is missing."
                )
            else:
                existing = (
                    Path(read_json(p)["writer_root"]) for p in registry.glob("shard-??.json")
                )
                require(
                    all(disjoint_roots(root, other) for other in existing),
                    "Wave writer roots must be disjoint.",
                )
                require(
                    not any(
                        (p / "wave-run.json").exists() or (p / "calibration-run.json").exists()
                        for p in root.parents
                    ),
                    "Cannot nest a wave writer inside an existing capture.",
                )
                root.mkdir(parents=True, exist_ok=True)
                entries(root, {"wave-run.json"})
                put_json(root / "wave-run.json", self.identity())
                put_json(path, owner)
        return self.checkpoint(name)

    def checkpoint(self, name: str) -> Path:
        """Locate immutable-file hashes kept outside the writable shard."""
        return self.registry.resolve() / self.wave_id / f"{name}-checkpoint.json"

    def verify_checkpoint(self, name: str, root: Path) -> None:
        """Detect a lost acknowledged file even if a crash appended newer, unacknowledged work."""
        checkpoint = self.checkpoint(name)
        if checkpoint.exists():
            current = journal_files(root)
            previous = read_json(checkpoint)["files"]
            require(
                all(current.get(k) == v for k, v in previous.items()),
                "Previously acknowledged wave journal changed.",
            )


class _WaveRenderer(Renderer):
    def __init__(self, pilot: PilotShard | None) -> None:
        super().__init__(REFERENCE_ASSETS)
        self._pilot = pilot

    def prepare(
        self,
        prefix: list[Turn],
        ancestors: list[tuple[str, Json]],
        *,
        owner: Json,
        decision: Json | None,
    ) -> Prompt:
        # A prior approval belongs to its exact pilot packet. Only a new intent uses the wave owner.
        if self._pilot:
            row = self._pilot.outcomes.get(prefix[-1].turn_id, {})
            if row.get("state") == "pending" and row.get("review"):
                require(decision is None, "Wave review conflicts with inherited decision.")
                return super().prepare(
                    prefix, ancestors, owner=self._pilot.owner, decision=row["review"]
                )
        return super().prepare(prefix, ancestors, owner=owner, decision=decision)


def open_journal(run: WaveRun, root: Path, source: WaveShard, *, create: bool) -> Shard:
    """Open one exclusive shard root, binding its staged queue digest and original run identity."""
    identity = run.identity()
    name = source.name
    directory = root / name
    run_path = root / "wave-run.json"
    entries(root, {run_path.name, name})
    require(read_json(run_path) == identity, "Wrong wave run, budget or handoff.")
    receipt = run.inputs.resolve(strict=True) / "wave-inputs.json"
    require(file_sha(receipt) == run.receipt_sha256, "Changed wave input receipt.")
    digest = read_json(receipt)["shards"][name]["file_sha256"]
    queue = Queue(name, digest, [f.turns for f in source.families])
    owner = {**identity, "shard": name, "queue_sha256": digest}
    if create:
        directory.mkdir(exist_ok=True)
        if not (directory / "owner.json").exists():
            entries(directory, set())
        with bound_shard_writes(directory, limit=run.shard_byte_limit):
            put_json(directory / "owner.json", owner)
            put_json(directory / "recipe.json", capture_recipe())
        for part in ("invocations", "turns"):
            (directory / part).mkdir(exist_ok=True)
    entries(directory, {"owner.json", "recipe.json", "turns", "invocations", "storage-stop.json"})
    require(
        read_json(directory / "owner.json") == owner
        and read_json(directory / "recipe.json") == capture_recipe(),
        "Wrong wave shard owner or recipe.",
    )
    allowed = {
        t.turn_id
        for f in source.families
        if f.next_ordinal is not None
        for t in f.turns[f.next_ordinal :]
    }
    entries(directory / "turns", allowed)
    return Shard(root, queue, owner, _WaveRenderer(source.pilot))


@dataclass
class WaveJournal:
    """Checked accepted files and scheduler balances at one point in a local shard's life."""

    verified: VerifiedShards
    families: dict[str, _Family]
    blocked: bool
    barriers: dict[str, dict[str, str]]

    def finished(self, target: int) -> bool:
        """A shard finishes only at a family boundary or after exhausting its source queue."""
        balances = [f.balance() for f in self.families.values()]
        return not self.blocked and not next_families(balances, MAX_CONCURRENT_FAMILIES, target)


def _replay_family(
    shard: Shard, source: WaveFamily, outcomes: dict[str, Json], verified: VerifiedShards
) -> _Family:
    family = _Family(source.turns)
    for turn in source.turns:
        row = outcomes.get(turn.turn_id, {})
        if row.get("state") != "committed":
            break
        raw = row["ancestor"]
        family.ancestors.append((raw["marker_sha256"], raw))
    if source.next_ordinal is None:
        family.previously_started = source.balance.started
        return family
    require(source.next_ordinal == len(family.ancestors), "Missing imported predecessor.")
    for depth in range(source.next_ordinal, len(family.turns)):
        state = shard.inspect(family.turns[: depth + 1], family.ancestors)
        require(len(state.attempts) <= 1, "Repeated wave attempt for one logical turn.")
        verified.add_turn(state, shard, verified.counts)
        if state.state != "committed":
            require(
                not any(
                    turn_path(shard.root, shard.queue, t).exists()
                    for t in family.turns[depth + 1 :]
                ),
                "Wave output exists behind an unsettled ancestor.",
            )
            family.current = state
            break
        family.ancestors.append(state.ancestor())
    return family


def _verify_barriers(
    shard: Shard, families: dict[str, _Family], runs: dict[str, Json]
) -> dict[str, dict[str, str]]:
    barriers = {}
    for f in families.values():
        state = f.current
        if state is None:
            continue
        if state.state == "rejected":
            path = state.attempts[-1].path
            barriers[state.turn.turn_id] = {
                n: file_sha(path / n) for n in ("intent.json", "enqueued.json", "final.json")
            }
        if state.state == "held":
            path = turn_path(shard.root, shard.queue, state.turn)
            barriers[state.turn.turn_id] = {"hold.json": file_sha(path / "hold.json")}
    closed = (r for r in runs.values() if r.get("durable_end"))
    expected = (pair for r in closed for pair in r["wave_barriers"].items())
    require(
        all(barriers.get(t) == evidence for t, evidence in expected),
        "Published wave hold or rejection is missing or changed.",
    )
    return barriers


def replay_journal(shard: Shard, source: WaveShard) -> WaveJournal:
    """Replay own attempts against exact source/ancestry and validate before recovery or merge."""
    directory = shard.root / source.name
    runs, _ = reconcile_receipts(directory, shard.queue, shard.owner)
    verified = VerifiedShards(runs=runs)
    outcomes = {k: v for s in source.pilot_segments() for k, v in s.outcomes.items()}
    families = {
        f.balance.family_id: _replay_family(shard, f, outcomes, verified) for f in source.families
    }
    barriers = _verify_barriers(shard, families, runs)
    opened = [
        turn_path(shard.root, shard.queue, f.turns[0]).exists()
        for f in source.families
        if f.state == "eligible" and not f.balance.started
    ]
    require(
        opened == sorted(opened, reverse=True),
        "Wave journal skipped frozen family admission order.",
    )
    blocked = any(f.state == "reconcile_origin" for f in source.families) or bool(
        source.pilot and source.pilot.storage_stop
    )
    uncertain = [
        f.current
        for f in families.values()
        if f.current and f.current.state not in ("pending", "held", "rejected", "recoverable")
    ]
    require(
        logical_bytes(directory) + HOST_RESERVE_BYTES < shard.owner["shard_byte_limit"],
        "Wave journal exceeds its byte cap.",
    )
    return WaveJournal(
        verified,
        families,
        blocked or bool(uncertain) or (directory / "storage-stop.json").exists(),
        barriers,
    )


@dataclass(frozen=True)
class WaveOrigin:
    """A quiescent shard root and the journal digest preserved outside that root."""

    root: Path
    journal_sha256: str


def journal_files(root: Path) -> dict[str, str]:
    """Hash immutable journal/owner files; accepted markers bind the verified tensors."""
    return {
        p.relative_to(root).as_posix(): file_sha(p)
        for p in root.rglob("*.json")
        if p.name != "progress.json" and not p.name.startswith(".writing-")
    }


def journal_sha256(root: Path) -> str:
    """Return a relocatable identity for one quiescent wave journal."""
    return sha(canonical(journal_files(root)))


def inspect_wave_origin(run: WaveRun, shard: int, root: Path) -> WaveOrigin:
    """Independently inspect a quiescent root, including after a crash without a return receipt."""
    require(type(shard) is int and 0 <= shard < len(TRAIN_SHARDS), "Not a training shard.")
    run.protect_sources(root)
    source = run.authenticate()[shard]
    root = root.resolve(strict=True)
    with lock_root(root, write=False):
        run.verify_checkpoint(source.name, root)
        replay_journal(open_journal(run, root, source, create=False), source)
        return WaveOrigin(root, journal_sha256(root))
