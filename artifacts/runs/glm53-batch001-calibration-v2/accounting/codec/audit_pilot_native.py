"""Independently reopen the Arm A tensors and check every source address against both frozen queues."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from glm_flash_drafter.features import CANONICAL_ARMS
from gpu.modal_workers.calibration_contract import canonical, capture_id, capture_recipe, ids_sha, sha
from gpu.modal_workers.calibration_queue import load_queue
from gpu.modal_workers.native_capture import NativeCaptureReader
from pilot_settlement import FROZEN, digest, read, require

DOMAINS = ("code", "math", "stem", "chat")
SHARDS = ("shard-00", "shard-01")
IDENTITY_SHA = "8b522fdd5f40cb6a6ece7eb29b42ae00c8aa2bcc37e8fe578928d8bc1290dc56"
RECIPE = sha(canonical(capture_recipe()))


def frozen_turns(queues, identities):
    require(digest(identities) == IDENTITY_SHA, "independent source identity file changed")
    verified = read(identities)["manifest"]
    source = {r["turn_id"]: r for r in verified}
    result = {}
    for i, name in enumerate(SHARDS):
        queue = load_queue((queues / (name + ".json")).resolve(strict=True))
        require(queue.sha256 == FROZEN[str(i)] and len(queue.families) == 100, "wrong frozen shard")
        for t in queue.turns:
            opening = ids_sha(t.offline_opening_ids) if t.user_ordinal == 0 else None
            expected = dict(turn_id=t.turn_id, family=t.family_id, ordinal=t.user_ordinal,
                            seed=t.generation_seed, source_row=t.source_row, shard=i,
                            domain=t.domain, admission_order=t.admission_order,
                            user_sha256=t.user_text_sha256, opening_ids_sha256=opening)
            require(t.turn_id not in result and source[t.turn_id] == expected and t.split == "train",
                    "foreign, duplicate or held-out source address")
            result[t.turn_id] = t
    require(set(source) == set(result) and len(verified) == len(result) == 246, "wrong frozen turn set")
    return result


def audit(queues, capture, identities):
    started = time.time_ns()
    capture = capture.resolve(strict=True)
    turns = frozen_turns(queues, identities)
    records = {}
    seen, replies, tokens, sizes = {}, Counter(), Counter(), Counter()
    families, shards, shard_bytes = Counter(), Counter(), Counter()
    lengths, followups, rows = [], [], 0
    manifest_file = capture / "native-capture.json"
    manifest_sha = None
    if manifest_file.exists():
        manifest = read(manifest_file)
        require(manifest["capture_recipe_sha256"] == RECIPE, "unqualified native recipe")
        records = {r["record_id"]: r for r in manifest["records"]}
        reader = NativeCaptureReader(capture, CANONICAL_ARMS["A"])
        try:
            manifest_sha = reader.manifest_sha256
            require(not list(reader.iter_split("val")) and not list(reader.iter_split("test")),
                    "held-out record in pilot")
            for _, sample in reader.iter_split("train"):
                tid = sample.record_id
                t, r = turns[tid], records[tid]
                require(tid not in seen and (sample.family, sample.domain, sample.split) ==
                        (t.family_id, t.domain, "train"), "duplicate native sample or wrong source")
                p, g = r["prompt_len"], r["output_len"]
                require(sample.loss_mask == (0,) * p + (1,) * g and
                        tuple(sample.hidden_states.shape) == (p + g - 1, 3, 4096)
                        and sample.token_ids[-1] == r["terminal_label"], "wrong label mask or feature rows")
                if t.user_ordinal:
                    require(all(f"{t.family_id}:t{i}" in records for i in range(t.user_ordinal)),
                            "missing compatible predecessor")
                    followups.append(tid)
                else:
                    require(sample.token_ids[:p] == tuple(t.offline_opening_ids), "wrong opener IDs")
                file = capture / r["file"]
                require(file.parent.parent.name == tid and file.name == "connector.safetensors"
                        and file.relative_to(capture).parts[:2] == (SHARDS[t.logical_shard], "turns"),
                        "accepted connector at a different source address")
                final = read(file.with_name("final.json"))
                require(final["prompt_token_ids"] + final["output_token_ids"] == list(sample.token_ids)
                        and final["stored_bytes"] == file.stat().st_size, "native IDs differ from the final delivery")
                seen[tid] = {"file": r["file"], "file_sha256": r["file_sha256"],
                             "prompt_len": p, "positions": g, "bytes": file.stat().st_size}
                sizes[t.domain] += file.stat().st_size
                shard_bytes[SHARDS[t.logical_shard]] += file.stat().st_size
                replies[t.domain] += 1
                tokens[t.domain] += g
                families[t.family_id] += g
                shards[SHARDS[t.logical_shard]] += g
                lengths.append(p)
                rows += p + g - 1
        finally:
            reader.close()
    require(set(records) == set(seen), "unread native record")
    return {
        "capture_id": capture_id(capture), "queue_sha256": FROZEN, "identity_file_sha256": IDENTITY_SHA,
        "native_manifest_sha256": manifest_sha,
        "native_manifest_file_sha256": digest(manifest_file) if manifest_sha else None,
        "retained_positions": sum(tokens.values()), "retained_replies": len(seen),
        "retained_feature_rows": rows, "retained_tensor_bytes": sum(sizes.values()),
        "accepted_families": len(families), "per_family_positions": dict(families),
        "positions_by_shard": {s: shards[s] for s in SHARDS},
        "tensor_bytes_by_shard": {s: shard_bytes[s] for s in SHARDS},
        "by_domain": {d: {"fresh_positions": tokens[d], "retained_replies": replies[d],
                          "retained_tensor_bytes": sizes[d]} for d in DOMAINS},
        "prompt_length_minmax": [min(lengths), max(lengths)] if lengths else [],
        "short_inputs": sum(n <= 2048 for n in lengths), "long_inputs": sum(n > 2048 for n in lengths),
        "compatible_successors": followups, "records": seen,
        "audit_started_unix_ns": started, "audit_finished_unix_ns": time.time_ns(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("queues_dir", type=Path)
    p.add_argument("capture_root", type=Path)
    p.add_argument("independent_identities", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.queues_dir, args.capture_root, args.independent_identities),
                     indent=2, sort_keys=True))
