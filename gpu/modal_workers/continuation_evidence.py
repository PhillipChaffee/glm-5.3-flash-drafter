"""Verify local, independently pinned V2 receipts. No provider client or network access."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from gpu.modal_workers.calibration_contract import SHARD_NAMES, Json, file_sha, read_json, require
from gpu.modal_workers.calibration_queue import QUEUE_SHA256
from gpu.modal_workers.native_capture import NATIVE_CAPTURE_MANIFEST
from gpu.modal_workers.native_wave_imports import (
    CAPTURE_RECIPE_SHA256,
    PilotImport,
    read_verified_pilot,
)

if TYPE_CHECKING:
    from pathlib import Path

    from gpu.modal_workers.calibration_queue import Queue

# External pins from the stopped production segment; a staging caller cannot replace them.
SOURCE_PINS = {
    "control/volume.json": "8d909388bf71f7122b284b533c8e5f8bb421970c286bce357627186db98b41c4",
    "control/terminal-decision.json": (
        "5c47c57f615b9eb2e4e5d971d97ab300c6444c5d018e4a6bad32975403024fb3"
    ),
    "control/before-resume-list.json": (
        "4da57ce5a7483b52042947e0e099a46add6ba23d900e8b2614e6a176e10a95c5"
    ),
    "readback-recovery/provider-inventory.json": (
        "1fa4d0bf026e4d369ae17c4b0ab95fbcce790dbfef905fdb06e41893dda5f937"
    ),
    "volume-readback.json": "4723de6a0f02ce63047f80622c06e0259312de8045ec81a6c17bf3b734be11f3",
}
SOURCE_MANIFEST = "61bbdf93482ff5c811eb7b1bac1fecdb68c234e56b310ab486116aab831753da"
TASK_RETURNS = "924b9adbc88ea1d8ac6f4558a941321dac7f1487d3a2cc46a1aadfd0db883dcd"
SLOTS = ("shard0-resume", "shard1-collect")
CONTROLLED = "shard0-prove-recovery"
EXTERNAL = "external_provider_interruption"
DISCONNECT = "local_client_disconnected"


def pinned(path: Path, digest: str) -> Json:
    """Read a plain local file only under an independently supplied hash."""
    require(file_sha(path) == digest, f"Changed pinned evidence: {path.name}")
    return read_json(path)


def _download(source: Path, evidence: dict[str, Json]) -> tuple[Path, Json]:
    volume, down = evidence["control/volume.json"], evidence["volume-readback.json"]
    inventory = evidence["readback-recovery/provider-inventory.json"]
    receipt = source / "control/readback.intent.json"
    require(
        volume["id"] == down["volume_id"] == inventory["volume_id"]
        and volume["capture_id"] == down["capture_id"] == inventory["capture_id"]
        and inventory["readback_intent_sha256"] == file_sha(receipt),
        "Mixed V2 capture or Volume.",
    )
    stop = evidence["control/terminal-decision.json"]
    require(
        read_json(receipt)["stopped_apps"] == stop["stopped_apps"]
        and stop["kind"] == "deliberately_stopped_partial"
        and all(
            r["state"] == "stopped" and int(r["tasks"]) == 0 for r in stop["stopped_apps"].values()
        ),
        "No quiescent V2 stop.",
    )
    files = down["objects"]
    listed = {e["path"]: e["bytes"] for e in inventory["entries"] if e["kind"] == "FILE"}
    require(
        listed == {k: v["bytes"] for k, v in files.items()}
        and down["queues"] == dict(zip(("0", "1"), QUEUE_SHA256, strict=True)),
        "Incomplete V2 inventory.",
    )
    download = source / "download"
    expected = set(files) | {f"capture/{NATIVE_CAPTURE_MANIFEST}"}
    require(
        {p.relative_to(download).as_posix() for p in download.rglob("*") if p.is_file()}
        == expected,
        "Downloaded files differ from the provider inventory.",
    )
    for name, attrs in files.items():
        path = download / name
        require(
            path.is_relative_to(download)
            and path.stat().st_size == attrs["bytes"]
            and file_sha(path) == attrs["sha256"],
            f"Downloaded V2 object changed: {name}",
        )
    return download, down


@dataclass(frozen=True)
class StoppedPilot:
    """Original native outcomes and the separate evidence for the externally closed tasks."""

    imported: PilotImport
    checkpoint: Json
    slots: dict[str, Json]
    volume_id: str
    task_receipt_sha256: str | None


def _slots(download: Path, imported: PilotImport, checkpoint: Json) -> dict[str, Json]:
    first = read_json(download / "leases" / CONTROLLED / "returned.json")
    require(
        first["result"]["invocation_id"] == checkpoint["invocation_id"]
        and first["capture_id"] == checkpoint["capture_id"] == imported.capture_id
        and first["call_id"] == checkpoint["call"]
        and first["result"]["status"] == "interrupted",
        "The controlled call differs.",
    )
    marker = download / checkpoint["marker_path"]
    require(
        file_sha(marker) == checkpoint["marker_sha256"]
        and read_json(marker)["file_sha256"] == checkpoint["tensor_sha256"]
        and first["result"]["accepted_events"]
        == [
            {
                "attempt": marker.parent.relative_to(
                    download / "capture" / SHARD_NAMES[0]
                ).as_posix(),
                "turn_id": checkpoint["turn_id"],
                "marker_sha256": checkpoint["marker_sha256"],
            }
        ],
        "Lost controlled recovery marker.",
    )
    result = {}
    for shard, slot in zip(SHARD_NAMES, SLOTS, strict=True):
        lease = read_json(download / "leases" / slot / "started.json")
        invs = imported.shards[shard].invocation_receipts
        candidates = [inv for inv, files in invs.items() if set(files) == {"start.json"}]
        require(
            len(candidates) == 1
            and lease["slot"] == slot
            and lease["capture_id"] == imported.capture_id
            and lease["queue_sha256"] == imported.shards[shard].owner["queue_sha256"],
            "Unexpected interrupted worker set.",
        )
        result[shard] = {**lease, "invocation_id": candidates[0]}
    return result


def _confirm_tasks(path: Path, digest: str, slots: dict[str, Json], stop: Json) -> None:
    """Require both terminal inputs in the saved provider export."""
    require(digest == TASK_RETURNS, "Provider terminal export is not the reviewed V2 snapshot.")
    proof = pinned(path.resolve(strict=True), digest)
    first = slots[SHARD_NAMES[0]]
    app = first["app_id"]
    stopped = datetime.fromisoformat(stop["stopped_apps"][app]["stopped_at"]).timestamp()
    require(
        datetime.fromisoformat(proof["utc"]).timestamp() >= stopped
        and len(proof["events"]) == len(slots),
        "Missing current provider task returns.",
    )
    observed = {t["slot"]: t for t in proof["events"]}
    for lease in slots.values():
        event = observed[lease["slot"]]
        require(
            len(event["graph"]) == 1
            and lease["app_id"] == event["app"] == app
            and event["capture_id"] == lease["capture_id"]
            and event["uuid"] == lease["lease_id"]
            and event["expected_input_from_volume"] == lease["input_id"],
            "Foreign terminal input.",
        )
        (graph,) = event["graph"]
        require(
            graph["function_call_id"] == event["call"] == lease["call_id"]
            and graph["input_id"] == lease["input_id"].partition(":")[0]
            and graph["status"] == "TERMINATED",
            "Task return is not bound to the interrupted input.",
        )


def reopen_v2(
    source: Path, queues: Path, inputs: list[Queue], *, tasks: Path | None, tasks_sha256: str | None
) -> StoppedPilot:
    """Verify the complete transfer, the existing sealed manifest and every native tensor."""
    source = source.resolve(strict=True)
    evidence = {key: pinned(source / key, value) for key, value in SOURCE_PINS.items()}
    download, down = _download(source, evidence)
    root = download / "capture"
    manifest = read_json(root / NATIVE_CAPTURE_MANIFEST)
    require(
        manifest["manifest_sha256"] == SOURCE_MANIFEST
        and manifest["capture_recipe_sha256"] == CAPTURE_RECIPE_SHA256,
        "Wrong sealed V2 manifest.",
    )
    imported = read_verified_pilot(
        queues,
        [root],
        {t.turn_id: t for q in inputs for t in q.turns},
        expected_capture_id=down["capture_id"],
    )
    require(
        set(imported.shards) == set(SHARD_NAMES)
        and all(s.origin_manifest_sha256 == SOURCE_MANIFEST for s in imported.shards.values()),
        "Both independently reopened shard origins are required.",
    )
    checkpoint = evidence["control/before-resume-list.json"]
    slots = _slots(download, imported, checkpoint)
    require(
        (tasks is None) == (tasks_sha256 is None),
        "Supply an independent hash for provider task returns.",
    )
    if tasks is not None and tasks_sha256 is not None:
        _confirm_tasks(tasks, tasks_sha256, slots, evidence["control/terminal-decision.json"])
    return StoppedPilot(imported, checkpoint, slots, down["volume_id"], tasks_sha256)
