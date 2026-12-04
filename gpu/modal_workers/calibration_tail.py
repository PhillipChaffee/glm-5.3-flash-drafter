"""Bounded continuation over a verified V2 prefix. The controller owns both detached calls."""

from __future__ import annotations

import math
import os
import time
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from gpu.modal_workers.calibration_contract import (
    MAX_OUTPUT,
    PILOT_TURNS,
    SHARD_NAMES,
    Json,
    capture_id,
    capture_recipe,
    file_sha,
    put_json,
    read_json,
    require,
)
from gpu.modal_workers.calibration_engine import open_engine
from gpu.modal_workers.calibration_history import Renderer
from gpu.modal_workers.calibration_journal import check_time, entries
from gpu.modal_workers.calibration_queue import Queue, load_queue
from gpu.modal_workers.calibration_receipts import reconcile_receipts
from gpu.modal_workers.calibration_state import Shard
from gpu.modal_workers.calibration_storage import MAX_SHARD_BYTES, bound_shard_writes
from gpu.modal_workers.continuation_evidence import TASK_RETURNS, pinned
from gpu.modal_workers.continuation_plan import RECEIPT, RETRY_ALL, SCHEMA, load_shard_plan
from gpu.modal_workers.native_wave_imports import CAPTURE_RECIPE_SHA256
from gpu.modal_workers.native_wave_journal import _WaveRenderer, disjoint_roots
from gpu.modal_workers.native_wave_writer import WaveEngine, _invoke

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from gpu.modal_workers.calibration_engine import Completion, NativeEngine, Request
    from gpu.modal_workers.native_wave_inputs import WaveShard

MAX_SECONDS = 80 * 60
_EXHAUST = MAX_OUTPUT * PILOT_TURNS + 1


class _MountedRenderer(_WaveRenderer):
    def __init__(self, source: WaveShard, assets: Path) -> None:
        Renderer.__init__(self, assets)
        self._pilot = source.pilot


def verify_prior(root: Path, queue: Queue, info: Json, plan_path: Path) -> None:
    """Check the actual read-only mounted owner, all its journal bindings and replay exclusions."""
    body = pinned(
        plan_path.with_name(queue.name + ".json"), info["shards"][queue.name]["file_sha256"]
    )
    original = body["source"]
    shard = root / queue.name
    require(
        capture_id(root) == info["source_capture_id"]
        and file_sha(root / "calibration-run.json") == original["run_file_sha256"]
        and file_sha(shard / "owner.json") == original["owner_sha256"]
        and read_json(shard / "owner.json") == original["owner"],
        "Wrong mounted V2 capture or owner.",
    )
    require(
        read_json(shard / "recipe.json") == capture_recipe()
        and not (shard / "storage-stop.json").exists(),
        "Different or storage-stopped V2 origin.",
    )
    for turn, row in original["outcomes"].items():
        _check_prior_turn(shard / "turns" / turn, row)
    reconcile_receipts(shard, queue, original["owner"])


def _check_prior_turn(directory: Path, row: Json) -> None:
    files, attempts = row["turn_files"], row["attempts"]
    if not directory.exists():
        require(not (files or attempts), "Missing V2 source turn.")
        return
    entries(directory, set(files) | {a["attempt"] for a in attempts})
    require(
        all(file_sha(directory / n) == v for n, v in files.items()),
        "Changed original hold or review.",
    )
    for attempt in attempts:
        path = directory / attempt["attempt"]
        expected = set(attempt["files"])
        if attempt["state"] == "committed":
            expected.add("connector.safetensors")
            require(
                (path / "connector.safetensors").stat().st_size
                == read_json(path / "final.json")["stored_bytes"],
                "Missing original accepted connector bytes.",
            )
        require(
            {p.name for p in path.iterdir()} == expected,
            "Different prior attempt or unconfirmed connector; no retry.",
        )
        require(
            all(file_sha(path / n) == v for n, v in attempt["files"].items()),
            "Changed V2 attempt evidence.",
        )


def tail_journal(  # noqa: PLR0913, PLR0917 - cross-origin journal binding
    root: Path,
    queue: Queue,
    info: Json,
    plan_sha: str,
    source: WaveShard,
    assets: Path,
    *,
    create: bool,
) -> Shard:
    """Open a new namespace; its plan ties every native turn to the immutable origin ledger."""
    uid = capture_id(root)
    require(uid != info["source_capture_id"], "Continuation requires a distinct capture UUID.")
    owner = {
        "schema": SCHEMA,
        "capture_id": uid,
        "source_capture_id": info["source_capture_id"],
        "source_volume_id": info["source_volume_id"],
        "policy": info["policy"],
        "handoff_sha256": plan_sha,
        "capture_recipe_sha256": CAPTURE_RECIPE_SHA256,
        "shard": queue.name,
        "queue_sha256": info["shards"][queue.name]["file_sha256"],
        "target_positions": _EXHAUST,
        "shard_byte_limit": MAX_SHARD_BYTES,
    }
    directory = root / queue.name
    if create:
        directory.mkdir(exist_ok=True)
        if not (directory / "owner.json").exists():
            entries(directory, set())
        put_json(directory / "owner.json", owner)
        put_json(directory / "recipe.json", capture_recipe())
        for key in ("invocations", "turns"):
            (directory / key).mkdir(exist_ok=True)
    entries(
        directory,
        {"owner.json", "recipe.json", "turns", "invocations", "storage-stop.json", "writer-claim"},
    )
    require(
        read_json(directory / "owner.json") == owner
        and read_json(directory / "recipe.json") == capture_recipe(),
        "Foreign continuation journal.",
    )
    allowed = {
        t.turn_id
        for f in source.families
        if f.next_ordinal is not None
        for t in f.turns[f.next_ordinal :]
    }
    entries(directory / "turns", allowed)
    return Shard(
        root,
        Queue(queue.name, owner["queue_sha256"], queue.families),
        owner,
        _MountedRenderer(source, assets),
    )


class _LazyEngine:
    def __init__(
        self,
        factory: Callable[[], AbstractContextManager[NativeEngine]],
        stack: ExitStack,
        deadline: float,
    ) -> None:
        self.factory, self.stack = factory, stack
        self.engine: WaveEngine | None = None
        self.deadline = deadline

    def enqueue(self, batch: list[Request]) -> list[tuple[str, str]]:
        if self.engine is None:
            self.engine = self.stack.enter_context(self.factory())
        check_time(self.deadline)
        return self.engine.enqueue(batch)

    def next_completions(self, deadline: float, progress: Callable[[], None]) -> list[Completion]:
        if self.engine is None:
            msg = "No submitted continuation request."
            raise RuntimeError(msg)
        return self.engine.next_completions(deadline, progress)

    def progress(self) -> Json:
        return self.engine.progress() if self.engine else {}

    def abort(self, internal: list[str]) -> None:
        if self.engine:
            self.engine.abort(internal)

    def cleanup(self, path: Path) -> None:
        if self.engine:
            self.engine.cleanup(path)


def _authority(auth: Json, info: Json, uid: str, digest: str, deadline: float) -> None:
    require(
        auth["decision"] == "authorize-separate-two-shard-continuation"
        and auth["shards"] == list(SHARD_NAMES)
        and auth["policy"] == info["policy"] == RETRY_ALL
        and auth["plan_sha256"] == digest
        and auth["source_capture_id"] == info["source_capture_id"] != uid == auth["capture_id"]
        and info["task_returns_sha256"] == auth["task_returns_sha256"] == TASK_RETURNS,
        "Missing distinct authority for the reviewed retry-all plan.",
    )
    cost = Decimal(str(auth["reserved_usd"]))
    require(
        cost.is_finite()
        and 0 < cost <= Decimal(69)
        and auth["approved_by"].strip()
        and auth["approval_ref"].strip()
        and auth["reservation_id"].strip(),
        "Invalid separate reservation.",
    )
    require(
        auth["issued_unix"] <= time.time() < auth["expires_unix"]
        and math.isfinite(deadline)
        and 0 < deadline - time.monotonic() <= min(MAX_SECONDS, auth["expires_unix"] - time.time()),
        "Invalid continuation deadline or lease.",
    )


def run_tail_shard(  # noqa: PLR0913 - exact bounded controller interface
    *,
    queue_path: str,
    plan_path: str,
    prior_capture_root: str,
    output_root: str,
    weights_path: str,
    assets_path: str,
    commit: Callable[[], None],
    deadline: float,
) -> Json:
    """Collect only eligible turns for this owner. Duplicate invocations cannot submit again."""
    authority_pin = os.environ.get("PILOT_TAIL_AUTHORITY_SHA256")
    require(bool(authority_pin), "Missing independently pinned continuation authority.")
    plan = Path(plan_path).resolve(strict=True)
    require(plan.name == RECEIPT, "Expected continuation receipt.")
    auth = pinned(plan.with_name("authority.json"), str(authority_pin))
    digest = auth["plan_sha256"]
    supplied = Path(queue_path)
    queue = load_queue(supplied.parent.resolve(strict=True) / supplied.name)
    root, prior, assets = (
        Path(p).resolve(strict=True) for p in (output_root, prior_capture_root, assets_path)
    )
    require(
        all(disjoint_roots(root, p) for p in (prior, plan.parent, assets, Path(queue_path).parent)),
        "Continuation output overlaps original inputs.",
    )
    info, source = load_shard_plan(plan.parent, digest, queue, assets=assets)
    _authority(auth, info, capture_id(root), digest, deadline)
    pinned(plan.with_name("provider-terminal-inputs.json"), TASK_RETURNS)
    verify_prior(prior, queue, info, plan)
    with bound_shard_writes(root / queue.name), ExitStack() as stack:
        journal = tail_journal(root, queue, info, digest, source, assets, create=True)
        commit()
        prior_runs, _ = reconcile_receipts(root / queue.name, journal.queue, journal.owner)
        claim = root / queue.name / "writer-claim"
        try:
            claim.mkdir()
        except FileExistsError:
            require(claim.is_dir() and not claim.is_symlink(), "Invalid continuation claim.")
            return {
                **journal.owner,
                "status": "existing_invocation_no_automatic_retry",
                "prior_invocations": sorted(prior_runs),
                "accepted_this_invocation": 0,
            }
        commit()
        if prior_runs:
            return {
                **journal.owner,
                "status": "existing_invocation_no_automatic_retry",
                "prior_invocations": sorted(prior_runs),
                "accepted_this_invocation": 0,
            }
        engine = _LazyEngine(lambda: open_engine(Path(weights_path), assets), stack, deadline)
        return _invoke(
            journal, source, engine, deadline=deadline, interrupt_after=None, commit=commit
        )
