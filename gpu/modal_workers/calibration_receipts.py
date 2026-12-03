"""Bind each durable invocation receipt to exact accepted markers in its exclusive shard."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import UUID

from gpu.modal_workers.calibration_contract import Json, file_sha, read_json, require
from gpu.modal_workers.calibration_journal import entries

if TYPE_CHECKING:
    from pathlib import Path

    from gpu.modal_workers.calibration_queue import Queue


@dataclass
class Publications:
    """Canonical shard-relative event identities, indexed by the invocation that published them."""

    all: list[Json] = field(default_factory=list)
    generated: dict[str, list[Json]] = field(default_factory=dict)
    recovered: dict[str, list[Json]] = field(default_factory=dict)
    sources: set[str] = field(default_factory=set)


def publications(shard: Path, queue: Queue) -> Publications:
    """Collect markers from their actual source/attempt directories, never from receipt paths."""
    result = Publications()
    known = {t.turn_id for t in queue.turns}
    for path in sorted(shard.glob("turns/*/attempt-*/accepted.json")):
        marker = read_json(path)
        turn = path.parent.parent.name
        require(
            turn in known and marker["turn_id"] == turn,
            "Repeated delivery or unknown accepted turn.",
        )
        known.remove(turn)
        require(
            (path.parent / "connector.safetensors").is_file(),
            "Acceptance marker lost its connector.",
        )
        source = read_json(path.parent / "intent.json")["invocation_id"]
        result.sources.add(source)
        publisher = marker["accepted_by_invocation"]
        event = {
            "turn_id": turn,
            "attempt": path.parent.relative_to(shard).as_posix(),
            "marker_sha256": file_sha(path),
        }
        result.all.append(event)
        index = result.generated if source == publisher else result.recovered
        index.setdefault(publisher, []).append(event)
    return result


def _check_end(start: Json, end: Json, accepted: Publications) -> None:
    inv = start["invocation_id"]
    new = accepted.generated.get(inv, [])
    recovered = accepted.recovered.get(inv, [])
    expected = sorted(
        [*start["prior_committed_events"], *new, *recovered], key=lambda r: r["attempt"]
    )
    require(
        len({e["attempt"] for e in expected}) == len(expected),
        "An invocation counted a marker twice.",
    )
    require(
        all(end[k] == v for k, v in start.items()) and end["durable_end"] is True,
        "Invocation start/end mismatch.",
    )
    require(
        end["accepted_events"] == new
        and end["recovered_events"] == recovered
        and end["observed_committed_events"] == expected,
        "End receipt conflicts with accepted events.",
    )
    for key, value in (
        ("accepted_this_invocation", len(new)),
        ("observed_committed_turns", len(expected)),
    ):
        require(
            type(end[key]) is int and end[key] == value,
            "End receipt has contradictory acceptance counts.",
        )
    require(
        end["status"]
        in ("interrupted", "storage_limit", "deadline", "blocked", "complete", "family_boundary"),
        "Invalid invocation terminal status.",
    )
    if end["status"] == "interrupted":
        require(
            bool(new) and len(new) == start["interrupt_after"],
            "Interrupted receipt lacks exact acceptances.",
        )


def reconcile_receipts(
    shard: Path, queue: Queue, owner: Json
) -> tuple[dict[str, Json], Publications]:
    """Compare all marked events and receipts before recovery, enqueue, or publishing a manifest."""
    accepted = publications(shard, queue)
    actual = {r["attempt"]: r for r in accepted.all}
    runs: dict[str, Json] = {}
    for path in (shard / "invocations").iterdir():
        require(
            path.is_dir() and not path.is_symlink() and str(UUID(path.name)) == path.name,
            "Invalid invocation directory.",
        )
        entries(path, {"start.json", "end.json", "error.json", "progress.json"})
        if not (path / "start.json").exists():
            entries(path, set())
            runs[path.name] = {**owner, "invocation_id": path.name, "status": "no_durable_start"}
            continue
        start = read_json(path / "start.json")
        require(
            all(start[k] == v for k, v in owner.items()) and start["invocation_id"] == path.name,
            "Mixed invocation owner.",
        )
        prior = start["prior_committed_events"]
        ids = [event["attempt"] for event in prior]
        require(
            ids == sorted(set(ids)) and all(actual.get(e["attempt"]) == e for e in prior),
            "Start receipt lost a prior accepted event.",
        )
        end_path = path / "end.json"
        if end_path.exists():
            require(not (path / "error.json").exists(), "Conflicting invocation end and error.")
            runs[path.name] = read_json(end_path)
            _check_end(start, runs[path.name], accepted)
        elif (path / "error.json").exists():
            runs[path.name] = {
                **start,
                "status": "invocation_error",
                "error": read_json(path / "error.json"),
            }
        else:
            runs[path.name] = {**start, "status": "no_durable_end"}
    started = {key for key, run in runs.items() if run["status"] != "no_durable_start"}
    require(
        (accepted.generated.keys() | accepted.recovered.keys() | accepted.sources) <= started,
        "Acceptance marker names an unknown publisher.",
    )
    _check_storage_stop(shard, owner, runs, started)
    return runs, accepted


def _check_storage_stop(shard: Path, owner: Json, runs: dict[str, Json], started: set[str]) -> None:
    stop = shard / "storage-stop.json"
    storage_runs = {k for k, run in runs.items() if run["status"] == "storage_limit"}
    if stop.exists():
        anchor = read_json(stop)
        require(
            all(anchor[k] == v for k, v in owner.items())
            and anchor["invocation_id"] in started
            and runs[anchor["invocation_id"]]["status"]
            in ("storage_limit", "no_durable_end", "invocation_error")
            and storage_runs <= {anchor["invocation_id"]},
            "Unbound shard storage stop.",
        )
    else:
        require(not storage_runs, "Terminal storage receipt lost its shard stop.")
