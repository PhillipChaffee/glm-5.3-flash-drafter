"""Per-turn, append-only attempts. A payload becomes training data only at its commit marker."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpu.modal_workers import native_capture
from gpu.modal_workers.calibration_contract import (
    CONTEXT,
    MAX_OUTPUT,
    MAX_PROMPT,
    STOPS,
    Json,
    canonical,
    capture_id,
    capture_recipe,
    check_ids,
    file_sha,
    put_json,
    read_json,
    require,
    sha,
)
from gpu.modal_workers.calibration_logprobs import validate_probes
from gpu.modal_workers.calibration_storage import connector_write
from gpu.modal_workers.native_capture import NativeCaptureRecord, build_native_capture_record

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from gpu.modal_workers.calibration_contract import Turn
    from gpu.modal_workers.calibration_history import Prompt
    from gpu.modal_workers.calibration_queue import Queue

_CHUNK = 2**20
_BYTES_PER_ROW = 3 * 4096 * 2 + 8
_HEADER_LIMIT = 4096
MAX_CONNECTOR_BYTES = (CONTEXT - 1) * _BYTES_PER_ROW + _HEADER_LIMIT
_EVENTS = {
    "intent.json",
    "enqueued.json",
    "final.json",
    "cutoff.json",
    "storage.json",
    "connector.partial",
    "connector.safetensors",
    "accepted.json",
}


class CaptureDeadlineError(TimeoutError):
    """The collector reached its own monotonic cutoff, rather than an I/O or engine timeout."""


def check_time(deadline: float) -> None:
    """Stop starting or copying work past the controller's monotonic deadline."""
    if time.monotonic() >= deadline:
        msg = "Calibration deadline reached."
        raise CaptureDeadlineError(msg)


def shard_owner(root: Path, queue: Queue) -> Json:
    """Bind the shard to its run, authenticated queue and native recipe."""
    return {
        "capture_id": capture_id(root),
        "shard": queue.name,
        "queue_sha256": queue.sha256,
        "capture_recipe_sha256": sha(canonical(capture_recipe())),
    }


def source_intent(turn: Turn, prompt: Prompt, owner: Json) -> Json:
    """The source and history evidence that must match on every retry."""
    return {
        **owner,
        **turn.address(),
        "prompt_token_ids": prompt.ids,
        "parent_markers": prompt.parents,
        "continuity": prompt.continuity,
    }


def entries(path: Path, allowed: set[str]) -> None:
    """Reject unexpected files, links and wrong owners, including mixed capture roots."""
    for child in path.iterdir():
        require(
            not child.is_symlink()
            and (child.name in allowed or (child.name.startswith(".writing-") and child.is_file())),
            f"Unexpected entry or link: {child}",
        )


def turn_path(root: Path, queue: Queue, turn: Turn) -> Path:
    """Use no path from an engine response or readback manifest to select a source turn."""
    return root / queue.name / "turns" / turn.turn_id


def attempts(turn_dir: Path) -> list[Path]:
    """Enumerate contiguous submission intents in original attempt order."""
    if not turn_dir.exists():
        return []
    paths = sorted(p for p in turn_dir.iterdir() if p.name.startswith("attempt-"))
    expected = {f"attempt-{n:04d}" for n in range(1, len(paths) + 1)}
    entries(turn_dir, expected | {"hold.json", "review-packet.json", "review.json"})
    require(all(p.is_dir() for p in paths), "Invalid attempt directory.")
    return paths


def start_intent(directory: Path, expected: Json, invocation: str) -> Path:
    """Allocate a new attempt; a pre-enqueue intent alone never counts as a generation."""
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"attempt-{len(attempts(directory)) + 1:04d}"
    path.mkdir()
    put_json(
        path / "intent.json",
        {**expected, "invocation_id": invocation, "intent_time_ns": time.time_ns()},
    )
    return path


def native_record(root: Path, path: Path, turn: Turn, final: Json) -> NativeCaptureRecord:
    """Build the project's native record from unmodified engine observations."""
    return build_native_capture_record(
        record_id=turn.turn_id,
        family=turn.family_id,
        split=turn.split,
        domain=turn.domain,
        file=(path / "connector.safetensors").relative_to(root).as_posix(),
        file_sha256=final["file_sha256"],
        prompt_token_ids=final["prompt_token_ids"],
        output_token_ids=final["output_token_ids"],
        finish_reason=final["finish_reason"],
        stop_reason=final["stop_reason"],
    )


def verify_tensor(root: Path, record: NativeCaptureRecord) -> None:
    """Run the native reader's hash, ID, shape, dtype and finiteness checks before admission."""
    # A shard cannot seal a global manifest. Use the same record-level read as read_sample.
    native_capture._read_tensors(root, record)  # noqa: SLF001


def _acceptance(path: Path, record: NativeCaptureRecord, publisher: str) -> Json:
    return {
        "turn_id": record.record_id,
        "accepted_by_invocation": publisher,
        "file_sha256": record.file_sha256,
        **{name: file_sha(path / name) for name in ("intent.json", "enqueued.json", "final.json")},
    }


def validate_reply(final: Json, ack: Json, expected: Json) -> None:
    """Apply the frozen vLLM stop precedence to both producer observations and readback."""
    require(
        final["request_id"] == ack["external_id"]
        and final["prompt_token_ids"] == expected["prompt_token_ids"],
        "Final engine request or prompt IDs differ.",
    )
    ids = final["output_token_ids"]
    require(isinstance(ids, list), "Expected original unpadded output IDs.")
    if ids:
        check_ids(ids, MAX_OUTPUT)
    finish, reason = final["finish_reason"], final["stop_reason"]
    prompt_len = len(final["prompt_token_ids"])
    require(0 < prompt_len <= MAX_PROMPT, "Prompt cannot reserve the full output bound.")
    if finish != "stop":
        require(
            reason is None and set(STOPS).isdisjoint(ids),
            "Non-stop outcome contains a native stop.",
        )
        if finish == "length":
            require(
                len(ids) == MAX_OUTPUT,
                "Length outcome did not reach the frozen 32768 output bound.",
            )
        else:
            require(
                finish in ("abort", "error") and len(ids) < MAX_OUTPUT,
                "Impossible engine interruption or unknown finish reason.",
            )
        require(
            not ({"file_sha256", "stored_bytes", "native_logprobs"} & final.keys()),
            "Rejected output claims a retained native payload.",
        )
        return
    require(
        bool(ids) and ids[-1] in STOPS and set(STOPS).isdisjoint(ids[:-1]),
        "Invalid natural stop IDs.",
    )
    expected_reason = None if ids[-1] == STOPS[0] else ids[-1]
    require(
        type(reason) is type(expected_reason) and reason == expected_reason,
        "Invalid native stop reason.",
    )
    validate_probes(final["native_logprobs"], ids, prompt_len)
    rows = prompt_len + len(ids) - 1
    payload_size = rows * _BYTES_PER_ROW
    require(
        payload_size < final["stored_bytes"] <= payload_size + _HEADER_LIMIT,
        "Connector payload length does not fit the engine IDs.",
    )


def connector_size(source: Path) -> int:
    """Reject an oversized single connector before hashing or writing any of it."""
    size = source.stat().st_size
    require(
        0 < size <= MAX_CONNECTOR_BYTES, f"Connector exceeds the {MAX_CONNECTOR_BYTES}-byte limit."
    )
    return size


@dataclass(frozen=True)
class Attempt:
    """Reconciled generation evidence, read from disk rather than a worker's cursor."""

    state: str
    path: Path
    ack: Json | None = None
    final: Json | None = None
    record: NativeCaptureRecord | None = None
    marker: str | None = None


def _payload(root: Path, path: Path, turn: Turn, final: Json, ack: Json) -> Attempt:
    record = native_record(root, path, turn, final)
    tensor = root / record.file
    part = path / "connector.partial"
    marker = path / "accepted.json"
    if marker.exists():
        published = read_json(marker)
        require(
            not part.exists()
            and published == _acceptance(path, record, published["accepted_by_invocation"])
            and file_sha(tensor) == record.file_sha256,
            f"Invalid acceptance marker: {path}",
        )
        return Attempt("committed", path, ack, final, record, file_sha(marker))
    require(not (part.exists() and tensor.exists()), "Conflicting uncommitted payloads.")
    if tensor.exists():
        require(file_sha(tensor) == record.file_sha256, f"Corrupt original connector: {tensor}")
    elif not part.exists() or part.stat().st_size < final["stored_bytes"]:
        return Attempt("partial", path, ack, final)
    else:
        require(file_sha(part) == record.file_sha256, f"Corrupt complete partial file: {part}")
    return Attempt("recoverable", path, ack, final, record)


def inspect_attempt(root: Path, path: Path, turn: Turn, expected: Json) -> Attempt:
    """Validate the attempt chain; only acknowledged enqueue counts as attempted."""
    entries(path, _EVENTS)
    present = {p.name for p in path.iterdir() if not p.name.startswith(".writing-")}
    if not present:
        return Attempt("empty", path)
    if present == {"connector.partial"}:
        # Without a terminal engine result these bytes cannot be bound to training labels.
        return Attempt("orphan_partial", path)
    intent = read_json(path / "intent.json")
    require(
        all(intent[k] == v for k, v in expected.items()),
        "Intent source, recipe or history mismatch.",
    )
    if "enqueued.json" not in present:
        require(
            present <= {"intent.json", "connector.partial"},
            "Payload without enqueue acknowledgement.",
        )
        return Attempt("intent_only", path)
    ack = read_json(path / "enqueued.json")
    require(
        ack["intent_sha256"] == file_sha(path / "intent.json")
        and all(isinstance(ack[k], str) and ack[k] for k in ("external_id", "internal_id")),
        "Enqueue acknowledgement differs from intent.",
    )
    if "cutoff.json" in present:
        cutoff = read_json(path / "cutoff.json")
        require(
            present == {"intent.json", "enqueued.json", "cutoff.json"}
            and cutoff["enqueue_sha256"] == file_sha(path / "enqueued.json")
            and cutoff["reason"] in ("deadline", "storage_limit"),
            "Invalid generation cutoff.",
        )
        state = "storage_cutoff" if cutoff["reason"] == "storage_limit" else "budget_cutoff"
        return Attempt(state, path, ack)
    if "final.json" not in present:
        require(
            present <= {"intent.json", "enqueued.json", "connector.partial"},
            "Payload without engine result.",
        )
        return Attempt("enqueued", path, ack)
    final = read_json(path / "final.json")
    validate_reply(final, ack, expected)
    if "storage.json" in present:
        storage = read_json(path / "storage.json")
        require(
            present == {"intent.json", "enqueued.json", "final.json", "storage.json"}
            and storage["final_sha256"] == file_sha(path / "final.json")
            and storage["connector_bytes"] == final["stored_bytes"],
            "Invalid storage cutoff.",
        )
        native_record(root, path, turn, final)
        return Attempt("storage_blocked", path, ack, final)
    if final["finish_reason"] != "stop":
        require(
            present == {"intent.json", "enqueued.json", "final.json"}, "Tensor on rejected turn."
        )
        return Attempt("rejected", path, ack, final)
    return _payload(root, path, turn, final, ack)


def admit(root: Path, attempt: Attempt, commit: Callable[[], None], publisher: str) -> Attempt:
    """Durably publish verified bytes before making the acceptance marker visible."""
    record = attempt.record
    if attempt.state != "recoverable" or record is None:
        msg = "No complete payload to admit."
        raise ValueError(msg)
    part = attempt.path / "connector.partial"
    if part.exists():
        part.rename(root / record.file)
    verify_tensor(root, record)
    commit()
    marker = attempt.path / "accepted.json"
    put_json(marker, _acceptance(attempt.path, record, publisher))
    commit()
    return Attempt("committed", attempt.path, attempt.ack, attempt.final, record, file_sha(marker))


def copy_connector(source: Path, attempt_path: Path, deadline: float) -> None:
    """Preserve a short write as evidence; never replace an existing paid artifact."""
    dest = attempt_path / "connector.partial"
    size = connector_size(source)
    with connector_write(dest, size), source.open("rb") as original, dest.open("xb") as part:
        remaining = size
        while remaining:
            check_time(deadline)
            chunk = original.read(min(remaining, _CHUNK))
            require(bool(chunk), "Original connector shortened during copy.")
            part.write(chunk)
            remaining -= len(chunk)
        require(not original.read(1), "Original connector grew during copy.")
        part.flush()
        os.fsync(part.fileno())
