"""Collect one fixed calibration shard; the caller owns the allocation, deadline and Volume."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from gpu.modal_workers.calibration_contract import (
    MAX_CONCURRENT_FAMILIES,
    SHARD_NAMES,
    Json,
    canonical,
    capture_recipe,
    file_sha,
    put_json,
    read_json,
    require,
)
from gpu.modal_workers.calibration_engine import Completion, NativeEngine, Request, open_engine
from gpu.modal_workers.calibration_history import Renderer
from gpu.modal_workers.calibration_journal import (
    admit,
    check_time,
    connector_size,
    copy_connector,
    entries,
    inspect_attempt,
    shard_owner,
    source_intent,
    start_intent,
    turn_path,
    validate_reply,
)
from gpu.modal_workers.calibration_queue import Queue, load_queue
from gpu.modal_workers.calibration_receipts import publications, reconcile_receipts
from gpu.modal_workers.calibration_state import Shard, TurnState
from gpu.modal_workers.calibration_storage import (
    StorageLimitError,
    bound_shard_writes,
    claim_final_receipts,
    final_used_reserve,
    lanes_with_terminal_space,
    observed_peak_shard_bytes,
)
from gpu.modal_workers.calibration_window import FamilyBalance, next_families

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpu.modal_workers.calibration_contract import Turn

_HEARTBEAT_SECONDS = 30


@dataclass
class _Family:
    turns: list[Turn]
    ancestors: list[tuple[str, Json]] = field(default_factory=list)
    current: TurnState | None = None
    previously_started: bool = False

    def balance(self) -> FamilyBalance:
        ready = self.current is not None and self.current.state not in ("rejected", "held")
        return FamilyBalance(
            self.turns[0].family_id,
            sum(len(raw["output_token_ids"]) for _, raw in self.ancestors),
            len(self.turns) - len(self.ancestors) if ready else 0,
            bool(
                self.previously_started
                or self.ancestors
                or (self.current and self.current.attempts)
            ),
        )

    def advance(
        self, shard: Shard, commit: Callable[[], None], deadline: float, publisher: str
    ) -> bool:
        while len(self.ancestors) < len(self.turns):
            check_time(deadline)
            depth = len(self.ancestors)
            self.current = shard.inspect(
                self.turns[: depth + 1], self.ancestors, commit, publisher=publisher
            )
            if self.current.state != "committed":
                # No descendant can have a generation without a committed predecessor.
                require(
                    not any(
                        turn_path(shard.root, shard.queue, t).exists()
                        for t in self.turns[depth + 1 :]
                    ),
                    "Orphaned descendant.",
                )
                return self.current.state not in ("rejected", "held")
            self.ancestors.append(self.current.ancestor())
        self.current = None
        return False

    def request(self, shard: Shard, invocation: str) -> Request:
        if self.current is None or self.current.prompt is None:
            msg = "No eligible turn to enqueue."
            raise ValueError(msg)
        state = self.current
        prompt = self.current.prompt
        path = turn_path(shard.root, shard.queue, state.turn)
        return Request(
            state.turn,
            prompt,
            start_intent(path, source_intent(state.turn, prompt, shard.owner), invocation),
        )


@dataclass(frozen=True)
class _Lane:
    family: _Family
    request: Request
    internal_id: str


@dataclass
class _Run:
    shard: Shard
    invocation: Path
    deadline: float
    commit: Callable[[], None]
    interrupt_after: int | None
    accepted: int = 0
    last_progress: float = 0.0
    outstanding: dict[str, _Lane] = field(default_factory=dict)
    external_ids: set[str] = field(default_factory=set)
    internal_ids: set[str] = field(default_factory=set)
    engine_progress: Callable[[], Json] = dict
    peak_spool_bytes: int = 0
    delivered: dict[str, Completion] = field(default_factory=dict)
    fixed_clock: bool = False

    def progress(self, event: str = "decoding") -> None:
        now = time.monotonic()
        if event == "decoding" and now - self.last_progress < _HEARTBEAT_SECONDS:
            return
        measured = self.engine_progress()
        self.peak_spool_bytes = max(self.peak_spool_bytes, measured.get("spool_bytes", 0))
        row = {
            "event": event,
            "time_ns": time.time_ns(),
            "accepted_this_invocation": self.accepted,
            "invocation_id": self.invocation.name,
            "outstanding": {
                key: lane.request.turn.turn_id for key, lane in self.outstanding.items()
            },
            "engine": measured,
            "observed_peak_spool_bytes": self.peak_spool_bytes,
            "observed_peak_shard_bytes": observed_peak_shard_bytes(),
        }
        put_json(self.invocation / "progress.json", row, replace=True)
        self.commit()
        print(canonical(row).decode(), flush=True)  # noqa: T201 - remote watchdog consumes stdout
        self.last_progress = now

    def _record_final(self, request: Request, result: Completion) -> None:
        path = request.path
        ack = read_json(path / "enqueued.json")
        require(
            result.request_id == ack["external_id"] and result.prompt_ids == request.prompt.ids,
            "Mismatched final request ID or engine prompt.",
        )
        final: Json = {
            "request_id": result.request_id,
            "prompt_token_ids": result.prompt_ids,
            "output_token_ids": result.output_ids,
            "finish_reason": result.finish,
            "stop_reason": result.stop,
            "final_time_ns": time.time_ns(),
        }
        if result.finish == "stop":
            if result.connector is None:
                msg = "No original connector on stopped request."
                raise ValueError(msg)
            size = connector_size(result.connector)
            final.update(
                file_sha256=file_sha(result.connector),
                stored_bytes=size,
                native_logprobs=result.native_logprobs,
            )
        validate_reply(final, ack, {"prompt_token_ids": request.prompt.ids})
        put_json(path / "final.json", final)

    def _persist(self, request: Request, result: Completion, deadline: float) -> TurnState:
        path = request.path
        expected = source_intent(request.turn, request.prompt, self.shard.owner)
        if result.finish == "stop" and result.connector is not None:
            inspect_attempt(self.shard.root, path, request.turn, expected)
            copy_connector(result.connector, path, deadline)
        attempt = inspect_attempt(self.shard.root, path, request.turn, expected)
        if attempt.state == "recoverable":
            attempt = admit(self.shard.root, attempt, self.commit, self.invocation.name)
        require(attempt.state in ("committed", "rejected"), "Incomplete connector copy.")
        return TurnState(request.turn, attempt.state, [attempt], request.prompt)

    def _enqueue(self, engine: NativeEngine, families: list[_Family]) -> None:
        requests = [family.request(self.shard, self.invocation.name) for family in families]
        self.commit()  # Durable intents do not establish that vLLM accepted a request.
        claim_final_receipts(r.path for r in requests)
        check_time(self.deadline)
        pairs = engine.enqueue(requests)
        try:
            self._ack(families, requests, pairs)
        except BaseException as exc:
            if self.fixed_clock:
                if not isinstance(exc, Exception):
                    raise
                msg = f"Unconfirmed enqueue acknowledgement: {exc}"
                raise RuntimeError(msg) from exc
            engine.abort([i for i, _ in pairs])
            raise

    def _cutoffs(self, exc: TimeoutError | StorageLimitError) -> None:
        reason = "deadline"
        if isinstance(exc, StorageLimitError):
            self.stop_storage(str(exc))
            reason = "storage_limit"
        for lane in self.outstanding.values():
            request = lane.request
            ack = request.path / "enqueued.json"
            final = request.path / "final.json"
            if ack.exists() and not final.exists():
                put_json(
                    request.path / "cutoff.json",
                    {"reason": reason, "time_ns": time.time_ns(), "enqueue_sha256": file_sha(ack)},
                )
        if reason == "storage_limit":
            self.record_storage_blocked_finals()
        self.commit()

    def record_storage_blocked_finals(self) -> None:
        """Retain original stopped-result evidence even when its connector cannot fit."""
        for lane in self.outstanding.values():
            path = lane.request.path
            final = path / "final.json"
            if final.exists() and not (path / "connector.safetensors").exists():
                end = read_json(final)
                if end["finish_reason"] == "stop":
                    put_json(
                        path / "storage.json",
                        {
                            "final_sha256": file_sha(final),
                            "connector_bytes": end["stored_bytes"],
                            "time_ns": time.time_ns(),
                            "detail": "Mounted shard storage stop.",
                        },
                    )

    def stop_storage(self, detail: str) -> None:
        path = self.shard.root / self.shard.queue.name / "storage-stop.json"
        if not path.exists():
            put_json(
                path,
                {
                    **self.shard.owner,
                    "invocation_id": self.invocation.name,
                    "reason": detail,
                    "time_ns": time.time_ns(),
                },
            )
            self.commit()

    def _finish(
        self,
        family: _Family,
        request: Request,
        result: Completion,
        engine: NativeEngine,
        deadline: float,
    ) -> None:
        family.current = state = self._persist(request, result, deadline)
        if state.state == "committed":
            family.ancestors.append(state.ancestor())
            self.accepted += 1
        if result.connector is not None:
            engine.cleanup(result.connector)
        del self.outstanding[result.request_id]
        del self.delivered[result.request_id]
        self.progress(state.state)

    def _ack(
        self, families: list[_Family], requests: list[Request], pairs: list[tuple[str, str]]
    ) -> None:
        returned_internal = {i for i, _ in pairs}
        returned_external = {e for _, e in pairs}
        require(
            len(returned_internal) == len(returned_external) == len(pairs) == len(requests)
            and all(isinstance(i, str) and i for i in returned_internal | returned_external)
            and self.external_ids.isdisjoint(returned_external)
            and self.internal_ids.isdisjoint(returned_internal),
            "Expected distinct internal and external engine request IDs.",
        )
        self.external_ids.update(returned_external)
        self.internal_ids.update(returned_internal)
        for family, request, (internal, external) in zip(families, requests, pairs, strict=True):
            self.outstanding[external] = _Lane(family, request, internal)
            put_json(
                request.path / "enqueued.json",
                {
                    "internal_id": internal,
                    "external_id": external,
                    "enqueue_time_ns": time.time_ns(),
                    "intent_sha256": file_sha(request.path / "intent.json"),
                },
            )
        self.progress("enqueued")

    def _window(self, indexed: dict[str, _Family], target: int | None) -> list[_Family]:
        limit = (
            MAX_CONCURRENT_FAMILIES
            if self.interrupt_after is None
            else min(MAX_CONCURRENT_FAMILIES, self.interrupt_after - self.accepted)
        )
        live = frozenset(lane.request.turn.family_id for lane in self.outstanding.values())
        ids = next_families([f.balance() for f in indexed.values()], limit, target, in_flight=live)
        slots = lanes_with_terminal_space(len(ids), outstanding=bool(self.outstanding))
        return [indexed[i] for i in ids[:slots]]

    def _retire(self, engine: NativeEngine) -> list[_Family]:
        results = engine.next_completions(self.deadline, self.progress)
        self.peak_spool_bytes = max(
            self.peak_spool_bytes, self.engine_progress().get("spool_bytes", 0)
        )
        self.record_finals(results)
        return self.finish_delivered(engine, self.deadline)

    def record_finals(self, results: list[Completion]) -> None:
        """Retain the delivered spool references until their terminal records are durable."""
        external = {r.request_id for r in results}
        require(
            len(external) == len(results)
            and bool(results)
            and external <= self.outstanding.keys()
            and external.isdisjoint(self.delivered),
            "Unknown or repeated final delivery.",
        )
        self.delivered.update((r.request_id, r) for r in results)
        # Materialize every returned final before any tensor copy, cleanup or bounded stop.
        for result in results:
            self._record_final(self.outstanding[result.request_id].request, result)
        self.commit()

    def finish_delivered(
        self, engine: NativeEngine, deadline: float, *, closing_storage: bool = False
    ) -> list[_Family]:
        """Persist already returned results within the copy deadline; this submits no work."""
        if final_used_reserve() and (
            not closing_storage or any(r.finish == "stop" for r in self.delivered.values())
        ):
            msg = "Returned final evidence used the reserved journal space."
            raise StorageLimitError(msg)
        finished = []
        for result in list(self.delivered.values()):
            check_time(deadline)
            lane = self.outstanding[result.request_id]
            self._finish(lane.family, lane.request, result, engine, deadline)
            finished.append(lane.family)
        return finished

    def drain(self, indexed: dict[str, _Family], target: int | None, engine: NativeEngine) -> bool:
        """Run rolling lanes on a supplied engine. The caller retires live lanes on a cutoff."""
        while True:
            check_time(self.deadline)
            if available := self._window(indexed, target):
                self._enqueue(engine, available)
            if not self.outstanding:
                return True
            finished = self._retire(engine)
            if self.accepted == self.interrupt_after:
                require(not self.outstanding, "Controlled interrupt left live lanes.")
                return False
            for family in finished:
                family.advance(self.shard, self.commit, self.deadline, self.invocation.name)

    def _drain(self, indexed: dict[str, _Family], target: int | None, engine: NativeEngine) -> bool:
        try:
            return self.drain(indexed, target, engine)
        except (TimeoutError, StorageLimitError) as exc:
            self._cutoffs(exc)
            raise
        finally:
            engine.abort([lane.internal_id for lane in self.outstanding.values()])

    def collect(
        self,
        families: list[_Family],
        weights: Path,
        assets: Path,
        target_positions: int | None = None,
    ) -> str:
        indexed = {f.turns[0].family_id: f for f in families}
        for family in families:
            family.advance(self.shard, self.commit, self.deadline, self.invocation.name)
        if any(
            f.current and f.current.state in ("storage_blocked", "storage_cutoff") for f in families
        ):
            msg = "Previously recorded storage cutoff prevents another generation."
            raise StorageLimitError(msg)

        if self._window(indexed, target_positions):
            self.progress("starting_engine")
            check_time(self.deadline)
            with open_engine(weights, assets) as engine:
                self.engine_progress = engine.progress
                self.progress("engine_ready")
                if not self._drain(indexed, target_positions, engine):
                    return "interrupted"
        if (
            target_positions is not None
            and sum(f.balance().retained_positions for f in families) >= target_positions
        ):
            return "family_boundary"
        return "blocked" if any(f.current is not None for f in families) else "complete"


def _open_shard(root: Path, queue: Queue, assets: Path, commit: Callable[[], None]) -> Shard:
    entries(root, {*SHARD_NAMES, "calibration-run.json"})
    owner = shard_owner(root, queue)
    directory = root / queue.name
    directory.mkdir(exist_ok=True)
    if not (directory / "owner.json").exists():
        entries(directory, set())
    entries(directory, {"owner.json", "recipe.json", "turns", "invocations", "storage-stop.json"})
    put_json(directory / "owner.json", owner)
    put_json(directory / "recipe.json", capture_recipe())
    for subdir in ("turns", "invocations"):
        (directory / subdir).mkdir(exist_ok=True)
    entries(directory / "turns", {t.turn_id for t in queue.turns})
    commit()
    return Shard(root, queue, owner, Renderer(assets))


def run_calibration_shard(  # noqa: PLR0913 - controller interface
    *,
    queue_path: str,
    output_root: str,
    weights_path: str,
    assets_path: str,
    commit: Callable[[], None],
    deadline: float,
    interrupt_after: int | None = None,
) -> Json:
    """Resume one shard. Deadline includes cold start; a host watchdog bounds native blocking calls.

    The caller supplies a dedicated output root with a shared calibration-run.json UUID4,
    an exclusive writer for this shard, the mounted target, pinned assets and weight receipt.
    Return complete, blocked, interrupted, deadline or storage_limit. Each shard has a
    fixed 16 GiB logical-byte cap; 1 MiB is reserved for host tracking.
    Source/engine/storage discrepancies raise and leave the evidence in place.
    """
    require(math.isfinite(deadline), "An absolute finite monotonic deadline is required.")
    require(
        interrupt_after is None or (type(interrupt_after) is int and interrupt_after > 0),
        "interrupt_after must be a positive number of new acceptances.",
    )
    supplied = Path(queue_path)
    queue = load_queue(supplied.parent.resolve(strict=True) / supplied.name)
    root, assets = Path(output_root).resolve(strict=True), Path(assets_path).resolve(strict=True)
    invocation = root / queue.name / "invocations" / str(uuid4())
    start = {
        "invocation_id": invocation.name,
        **shard_owner(root, queue),
        "start_time_ns": time.time_ns(),
        "deadline_monotonic": deadline,
        "start_monotonic": time.monotonic(),
        "interrupt_after": interrupt_after,
    }
    with bound_shard_writes(root / queue.name):
        try:
            shard = _open_shard(root, queue, assets, commit)
            _, prior = reconcile_receipts(root / queue.name, queue, shard.owner)
            start["prior_committed_events"] = prior.all
            anchor = root / queue.name / "storage-stop.json"
            if anchor.exists():
                stop = read_json(anchor)
                return {
                    **start,
                    "status": "storage_limit",
                    "detail": stop["reason"],
                    "storage_stop_invocation": stop["invocation_id"],
                    "end_time_ns": time.time_ns(),
                    "durable_end": False,
                    "accepted_this_invocation": 0,
                    "observed_committed_turns": len(prior.all),
                }
            invocation.mkdir()
            put_json(invocation / "start.json", start)
            commit()
        except StorageLimitError as exc:
            # Even a new receipt may not fit on an externally filled mount.
            return {
                **start,
                "status": "storage_limit",
                "detail": str(exc),
                "end_time_ns": time.time_ns(),
                "durable_end": False,
                "accepted_this_invocation": 0,
                "observed_committed_turns": 0,
            }
        return _invoke(
            _Run(shard, invocation, deadline, commit, interrupt_after),
            Path(weights_path),
            assets,
            start,
        )


def _invoke(run: _Run, weights: Path, assets: Path, start: Json) -> Json:
    invocation, commit = run.invocation, run.commit
    families = [_Family(family) for family in run.shard.queue.families]
    detail = None
    try:
        status = run.collect(families, weights, assets)
    except TimeoutError:
        status = "deadline"
    except StorageLimitError as exc:
        status, detail = "storage_limit", str(exc)
        run.stop_storage(detail)
    except Exception as exc:
        put_json(
            invocation / "error.json",
            {"type": type(exc).__name__, "detail": str(exc), "time_ns": time.time_ns()},
        )
        commit()
        raise
    accepted = publications(run.shard.root / run.shard.queue.name, run.shard.queue)
    new = accepted.generated.get(invocation.name, [])
    result = {
        **start,
        "status": status,
        "detail": detail,
        "durable_end": True,
        "end_time_ns": time.time_ns(),
        "accepted_events": new,
        "recovered_events": accepted.recovered.get(invocation.name, []),
        "observed_committed_events": accepted.all,
        "accepted_this_invocation": len(new),
        "observed_peak_spool_bytes": run.peak_spool_bytes,
        "observed_peak_shard_bytes": observed_peak_shard_bytes(),
        "observed_committed_turns": len(accepted.all),
        "observed_turn_states": dict(Counter(f.current.state for f in families if f.current)),
    }
    put_json(invocation / "end.json", result)
    commit()
    return result
