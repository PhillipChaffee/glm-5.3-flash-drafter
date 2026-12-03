"""Replay a family's complete committed prefix and determine its next eligible user turn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpu.modal_workers.calibration_contract import (
    Json,
    canonical,
    file_sha,
    put_json,
    read_json,
    require,
    sha,
)
from gpu.modal_workers.calibration_history import HistoryHoldError, Prompt, Renderer
from gpu.modal_workers.calibration_journal import (
    Attempt,
    admit,
    attempts,
    inspect_attempt,
    source_intent,
    turn_path,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from gpu.modal_workers.calibration_contract import Turn
    from gpu.modal_workers.calibration_queue import Queue


@dataclass
class TurnState:
    """One reviewed turn's eligibility and original attempt evidence."""

    turn: Turn
    state: str
    attempts: list[Attempt]
    prompt: Prompt | None = None
    reason: str | None = None

    def ancestor(self) -> tuple[str, Json]:
        """Return only the durable acceptance marker and actual engine response."""
        last = self.attempts[-1]
        if last.marker is None or last.final is None:
            msg = "An uncommitted attempt cannot become history."
            raise ValueError(msg)
        return last.marker, last.final


@dataclass
class Shard:
    """One worker's disjoint slice of a capture, also opened independently by readback."""

    root: Path
    queue: Queue
    owner: Json
    renderer: Renderer

    def _hold(
        self,
        turn: Turn,
        err: HistoryHoldError,
        parents: list[str],
        commit: Callable[[], None] | None,
    ) -> TurnState:
        directory = turn_path(self.root, self.queue, turn)
        require(not attempts(directory), "Submission despite unqualified history.")
        marker = directory / "hold.json"
        packet = directory / "review-packet.json"
        decision = directory / "review.json"
        require(not decision.exists() or packet.exists(), "Review without a packet.")
        packet_sha = sha(canonical(err.packet) + b"\n") if err.packet is not None else None
        reason = str(err) if not decision.exists() else "Semantic continuity needs offline review."
        expected = {
            **self.owner,
            **turn.address(),
            "parent_markers": parents,
            "reason": reason,
            "review_packet_sha256": packet_sha,
        }
        if commit is not None:
            directory.mkdir(exist_ok=True, parents=True)
            if err.packet is not None:
                put_json(packet, err.packet)
            put_json(marker, expected)
            commit()
        if not marker.exists():
            require(not decision.exists(), "Reviewed hold marker is missing.")
            return TurnState(turn, "pending", [], reason=str(err))
        require(read_json(marker) == expected, "Hold does not match original source or history.")
        require(
            (file_sha(packet) if packet.exists() else None) == packet_sha, "Wrong review packet."
        )
        return TurnState(turn, "held", [], reason=str(err))

    def inspect(
        self,
        prefix: list[Turn],
        ancestors: list[tuple[str, Json]],
        commit: Callable[[], None] | None = None,
        *,
        publisher: str | None = None,
    ) -> TurnState:
        """Replay the expected input and optionally recover an interrupted commit."""
        turn = prefix[-1]
        directory = turn_path(self.root, self.queue, turn)
        review = directory / "review.json"
        decision = read_json(review) if review.exists() else None
        try:
            prompt = self.renderer.prepare(prefix, ancestors, owner=self.owner, decision=decision)
        except HistoryHoldError as err:
            return self._hold(turn, err, [digest for digest, _ in ancestors], commit)
        if decision is not None:
            self._validate_review(directory, prefix, ancestors, decision)
        else:
            require(not (directory / "hold.json").exists(), "Unresolved hold on submitted turn.")
        expected = source_intent(turn, prompt, self.owner)
        history = [inspect_attempt(self.root, path, turn, expected) for path in attempts(directory)]
        if not history:
            return TurnState(turn, "pending", [], prompt)
        require(
            all(
                a.state
                not in ("committed", "rejected", "recoverable", "storage_blocked", "storage_cutoff")
                for a in history[:-1]
            ),
            "Repeated delivery after a terminal or recoverable attempt.",
        )
        last = history[-1]
        if last.state == "recoverable" and commit is not None:
            if publisher is None:
                msg = "Recovery requires the identity of the publishing invocation."
                raise ValueError(msg)
            last = history[-1] = admit(self.root, last, commit, publisher)
        return TurnState(turn, last.state, history, prompt)

    def _validate_review(
        self, directory: Path, prefix: list[Turn], ancestors: list[tuple[str, Json]], decision: Json
    ) -> None:
        try:
            self.renderer.prepare(prefix, ancestors, owner=self.owner, decision=None)
        except HistoryHoldError as err:
            require(
                err.packet is not None
                and decision["packet_sha256"]
                == file_sha(directory / "review-packet.json")
                == sha(canonical(err.packet) + b"\n"),
                "Decision refers to different history.",
            )
            hold = read_json(directory / "hold.json")
            require(
                hold
                == {
                    **self.owner,
                    **prefix[-1].address(),
                    "reason": str(err),
                    "parent_markers": [d for d, _ in ancestors],
                    "review_packet_sha256": decision["packet_sha256"],
                },
                "Mismatched semantic hold.",
            )
        else:
            msg = "Unexpected review of an automatically eligible turn."
            raise ValueError(msg)
