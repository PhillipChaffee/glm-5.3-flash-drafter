"""Build the trainer index from the two verified readbacks and original mounted paths."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from glm_flash_drafter.features import CANONICAL_ARMS
from gpu.modal_workers.native_capture import NativeCaptureReader, NativeCaptureRecord, native_manifest_sha256

RUN = Path(__file__).resolve().parent
WAVE = RUN.parent / "glm53-batch001-fixed-clock-wave-01"
PILOT = RUN.parent / "glm53-batch001-calibration-tail/postflight-20261205T011957380229Z/readback"
RECIPE = "129953330b7efd2a875408e468305d30b4fbe9ac1d651878e8590beaae92e886"
PILOT_DIGEST = "4014d64148432b965df126c005f921e69c026bf26560205f765f3612b7a4e990"
WAVE_REPORT = "5e160caf18766a0458a62bedaa2d8d931dfac23f2c71fa02449d4aeecceee727"
VOLUMES = {
    "v2": ["glm53-batch001-first200-native-calibration-v2", "vo-SjvlCK2sctxD5aVhfKUOCd"],
    "tail": ["glm53-batch001-first200-native-tail-v1", "vo-ep7B5Rdn4tj43MPbqxQan3"],
    "wave": ["glm53-batch001-first10m-fixed-clock-wave-v1", "vo-ot1n2QX0q22P24gJd84dRd"],
}


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def publish(path, value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify(path.read_bytes() == data, f"Different existing receipt at {path}")
    else:
        with path.open("xb") as out:
            out.write(data)


def prepare():
    pilot_root = PILOT / "combined-capture"
    reader = NativeCaptureReader(pilot_root, CANONICAL_ARMS["A"])
    verify(reader.manifest_sha256 == PILOT_DIGEST, "Pilot reader did not reproduce the seal")
    reader.close()
    pilot = load(pilot_root / "native-capture.json")
    origins = pilot_root / "native-origins.json"
    verify(load(PILOT / "report.json")["combined_native"]["origins_sha256"] == digest(origins), "Pilot origins changed")
    verify(pilot["capture_recipe_sha256"] == RECIPE, "Different pilot recipe")
    pilot_by_id = {r["record_id"]: r for r in pilot["records"]}
    records = []
    groups = {}

    def add(record, group):
        verify(record.split == "train" and record.record_id not in groups, "Repeated turn or nontraining split")
        groups[record.record_id] = group
        records.append(record)

    for origin in load(origins)["files"]:
        r = NativeCaptureRecord(**origin["record"])
        key = origin["origin"]
        a = origin["source_address"]
        verify(key in {"v2", "tail"} and origin["owner"]["capture_recipe_sha256"] == RECIPE, "Unrecognized pilot origin")
        verify(r.record_id == f"{r.family}:t{origin['user_ordinal']}" and a["split"] == "train" and r.domain == a["domain"], "Invalid pilot turn")
        verify(asdict(replace(r, file=origin["merged_file"])) == pilot_by_id.pop(r.record_id), "Pilot lineage mismatch")
        add(replace(r, file=f"{key}/capture/{r.file}"), key)
    verify(not pilot_by_id and len(records) == 184 and sum(r.output_len for r in records) == 513103, "Pilot credit mismatch")

    report = WAVE / "readback/verified-wave.json"
    verify(digest(report) == WAVE_REPORT == load(WAVE / "capture-result.json")["native_report_sha256"], "Wave readback changed")
    wave = load(report)
    verify(wave["volume_id"] == VOLUMES["wave"][1], "Wave volume mismatch")
    queues = {}
    for path in sorted((WAVE / "inputs").glob("shard-??.json")):
        q = load(path)
        verify(q["split"] == "train" and q["capture_recipe_sha256"] == RECIPE and q["prior_manifest_sha256"] == PILOT_DIGEST, "Different wave recipe")
        queues[q["shard"]] = (digest(path), {f"{t['family_id']}:t{t['user_ordinal']}": t for t in q["turns"]})
    for entry in wave["native_records"]:
        r = NativeCaptureRecord(**entry["native_record"])
        qs, turns = queues[entry["shard"]]
        t = turns[r.record_id]
        verify(qs == entry["queue_sha256"] and entry["capture_id"] == wave["wave_id"], "Unverified wave origin")
        verify((t["family_id"], t["source_row"], t["domain"], t["split"], t["user_ordinal"]) ==
               (r.family, entry["source_row"], r.domain, r.split, entry["user_ordinal"]), "Training assignment mismatch")
        verify(entry["turn_id"] == r.record_id and entry["positions"] == r.output_len and
               entry["provider_path"] == f"capture/{r.file}", "Different retained wave file")
        add(replace(r, file="wave/" + entry["provider_path"]), entry["shard"])
    records.sort(key=lambda r: r.record_id)
    positions = sum(r.output_len for r in records)
    verify(len(queues) == 10 and len(records) == 3379 and positions == 10004436, "Incorrect combined corpus")
    manifest = {**pilot, "records": [asdict(r) for r in records], "manifest_sha256": native_manifest_sha256(records, RECIPE)}
    out = RUN / "inputs"
    publish(out / "native-capture.json", manifest)
    indices = {}
    for i, r in enumerate(records):
        group = groups[r.record_id]
        if group not in indices or r.prompt_len + r.output_len < sum((records[indices[group]].prompt_len, records[indices[group]].output_len)):
            indices[group] = i
    indices["pilot-followup"] = min((i for i, r in enumerate(records) if not r.record_id.endswith(":t0")), key=lambda i: records[i].prompt_len + records[i].output_len)
    proof = {"manifest_sha256": manifest["manifest_sha256"], "capture_recipe_sha256": RECIPE, "pilot_manifest_sha256": PILOT_DIGEST,
             "wave_report_sha256": WAVE_REPORT, "total_positions": positions, "total_replies": len(records),
             "positions_by_origin": {k: sum(r.output_len for r in records if groups[r.record_id] == k) for k in sorted(set(groups.values()))},
             "retained_replies_by_domain": dict(Counter(r.domain for r in records)), "probes": indices, "volume_names_and_ids": VOLUMES}
    publish(out / "handoff.json", proof)
    reader = NativeCaptureReader(out, CANONICAL_ARMS["A"])
    verify(reader.manifest_sha256 == proof["manifest_sha256"], "New manifest failed the training reader")
    reader.close()
    print(json.dumps({k: proof[k] for k in ("manifest_sha256", "total_positions", "total_replies", "probes")}))


if __name__ == "__main__":
    prepare()
