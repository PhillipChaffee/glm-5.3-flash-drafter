"""Reconcile a fixed pilot on local disk and publish a forecast only from qualified evidence."""

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_pilot_native import RECIPE, SHARDS, audit, frozen_turns
from glm_flash_drafter.features import CANONICAL_ARMS
from gpu.modal_workers.calibration_contract import capture_recipe
from gpu.modal_workers.calibration_logprobs import validate_probes
from gpu.modal_workers.calibration_readback import readback
from gpu.modal_workers.native_capture import NativeCaptureReader
from pilot_limits import FIRST_CONNECTOR_BYTES, STAGES
from pilot_receipts import join_leases
from pilot_settlement import (FROZEN, RUN, archive_current, decimal, digest, fingerprint, publish, read,
                              require, scope, utc, verify_settlement)

FIRST, LEFT, RIGHT = "shard0-prove-recovery", "shard0-resume", "shard1-collect"
NS = 10**9
SETTLED_TURNS = {"committed", "rejected", "held", "held_ancestor", "rejected_ancestor"}
TARGET_TEACHER = "local independent download and published target head/RMSNorm"
FIXTURE_TEACHER = "offline fixture: synthetic teacher checks; not published target evidence"


def transfer(record):
    vol, auth, sub, terminal = scope(record)
    down = read(record / "volume-readback.json")
    ctl, dest = record / "control", record / "download"
    get = read(ctl / "readback.intent.json")
    require(dest.resolve(strict=True) == dest and (record / "reader-report").resolve(strict=True) ==
            record / "reader-report", "aliased download or reader report directory")
    require(down["run"] == RUN and down["volume_id"] == vol["id"] == get["volume_id"]
            and down["capture_id"] == vol["capture_id"] == get["capture_id"]
            and down["queues"] == auth["queues"] == FROZEN
            and get["authorization_sha256"] == digest(record / "pilot-authorization.json"),
            "download does not belong to the authorization")
    stage = read(record / "staging.json")
    review = read(record / "independent-dry-review.json")
    require(stage["queues"] == FROZEN and stage["native_recipe_sha256"] == RECIPE
            and stage["stage_release_sha256"] == capture_recipe()["release_sha256"]
            and stage["code_sha256"] == auth["code_sha256"] == review["code_sha256"]
            and auth["review_sha256"] == digest(record / "independent-dry-review.json")
            and review["passed"] is True, "wrong reviewed producer identity")
    require(0 < sub["utc_unix"] <= terminal["utc_unix"] <= get["utc_unix"]
            <= down["from_unix"] <= down["to_unix"] <= time.time(), "invalid submit/get chronology")
    objects = down["objects"]
    require("capture/native-capture.json" not in objects, "remote manifest substituted for local seal")
    files = {}
    for p in dest.rglob("*"):
        require(not p.is_symlink(), "aliased downloaded path")
        if p.is_dir():
            continue
        require(p.is_file() and p.stat().st_nlink == 1, "not a single regular downloaded file")
        name = p.relative_to(dest).as_posix()
        if name == "capture/native-capture.json":
            continue
        require(name in objects, f"unjournaled downloaded object: {name}")
        parts = Path(name).parts
        require(name == "capture/calibration-run.json"
                or (len(parts) >= 3 and parts[0] == "capture" and parts[1] in SHARDS)
                or (len(parts) == 3 and parts[0] == "leases" and parts[1] in STAGES
                    and parts[2] in {"started.json", "returned.json"}), "unexpected object kind")
        files[name] = {"bytes": p.stat().st_size, "sha256": digest(p)}
    require(objects == files and 0 < sum(x["bytes"] for x in files.values()) == down["bytes"]
            <= get["get_limit_gib"] * 2**30 and get["get_limit_gib"] == 32,
            "included file digest, set, or transfer byte count differs")
    require(files["capture/calibration-run.json"]["sha256"] == vol["identity_sha256"]
            and read(dest / "capture/calibration-run.json") == {"capture_id": vol["capture_id"]},
            "downloaded UUID differs")
    return down, sub, terminal, stage


def source_metrics(order, turns, native, report):
    expected = sorted(turns.values(), key=lambda t: (t.admission_order, t.user_ordinal))
    require(len(order) == len(expected), "missing source outcomes")
    attempted, accepted, paid = defaultdict(set), {}, defaultdict(list)
    states, repeat, uncertain, cutoff = Counter(), [], [], Counter()
    for t, row in zip(expected, order, strict=True):
        tid, shard = t.turn_id, SHARDS[t.logical_shard]
        require(row["shard"] == shard and all(row[k] == v for k, v in t.address().items()),
                "source identity or admission order differs")
        states[row["state"]] += 1
        record = native["records"].get(tid)
        require((record is not None) == (row["state"] == "committed")
                and row["retained_positions"] == (record["positions"] if record else 0),
                "independent native record differs from source-order result")
        if len(row["attempts"]) > 1:
            repeat.append(tid)
        for a in row["attempts"]:
            if "external_id" not in a:
                uncertain.append(tid)
            else:
                attempted[shard].add(t.family_id)
                paid[a["invocation_id"]].append(tid)
                if "final_time_ns" not in a and a["state"] != "budget_cutoff":
                    uncertain.append(tid)
            if a["state"] not in {"committed", "rejected", "budget_cutoff", "storage_blocked"}:
                uncertain.append(tid)
            if a.get("finish_reason") == "length":
                cutoff["length"] += 1
            if a["state"] == "budget_cutoff":
                cutoff["budget"] += 1
            if a["state"] == "committed":
                require(tid not in accepted and record is not None and a["output_tokens"] == record["positions"]
                        and Path(record["file"]).parent.name == a["attempt"], "repeated or unbound accepted turn")
                accepted[tid] = a["invocation_id"]
    require(set(accepted) == set(native["records"]) and native["by_domain"] == report["by_domain"],
            "domain totals or retained IDs disagree")
    counts = report["counts"]
    require(counts["retained_replies"] == len(accepted) and counts["fresh_positions"] == native["retained_positions"]
            and counts["retained_tensor_bytes"] == native["retained_tensor_bytes"]
            and counts["acknowledged_enqueues"] == sum(map(len, paid.values()))
            and counts["length_cutoffs"] == cutoff["length"] and counts["budget_cutoff_attempts"] == cutoff["budget"],
            "native totals and source counts disagree")
    for shard in SHARDS:
        s = report["shards"][shard]
        require(len(attempted[shard]) == s["attempted_families"] == 100 - s["unattempted_families"]
                and s["fresh_positions"] == native["positions_by_shard"][shard]
                and s["retained_tensor_bytes"] == native["tensor_bytes_by_shard"][shard],
                "shard source denominator or retained tensor totals differ")
    return {
        "attempted_family_ids": {s: sorted(attempted[s]) for s in SHARDS},
        "accepted_turn_invocations": accepted, "enqueued_turns_by_invocation": dict(paid),
        "frozen_candidate_turns_by_domain": dict(Counter(t.domain for t in expected)),
        "multiple_attempt_turns": repeat, "uncertain_attempt_turns": sorted(set(uncertain)),
        "source_states": dict(states), "counts": counts, "shard_counts": report["shards"],
    }


def capture_audit(record, queues):
    """Time a real independent replay. Preserve the first validated finish across later billing exports."""
    wall_start = time.time_ns()
    tick = time.monotonic_ns()
    down, sub, terminal, stage = transfer(record)
    capture, supplied = record / "download/capture", record / "reader-report"
    report, order = read(supplied / "report.json"), read(supplied / "source-order.json")
    manifest = capture / "native-capture.json"
    require(report["status"] in {"complete", "incomplete"} and not report["discrepancies"]
            and report["capture_id"] == down["capture_id"] and report["capture_recipe_sha256"] == RECIPE
            and manifest.is_file() == (report["manifest_sha256"] is not None),
            "missing independent reader seal or invalid readback")
    with TemporaryDirectory(dir=record, prefix=".reader-crosscheck-") as tmp:
        replay = readback(queues, capture, Path(tmp))
        require(replay == report and all(digest(supplied / n) == digest(Path(tmp) / n)
                                        for n in ("report.json", "source-order.json")),
                "independent replay differs from supplied native reader reports")
    ident = record / "independent-queue-identity.json"
    native = audit(queues, capture, ident)
    require(native["capture_id"] == down["capture_id"] and native["native_manifest_sha256"] == report["manifest_sha256"],
            "native/reader/download identities differ")
    sources = source_metrics(order, frozen_turns(queues, ident), native, report)
    immutable = {"queue_sha256": FROZEN, "capture_id": down["capture_id"], "volume_id": down["volume_id"],
                 "transfer_objects_sha256": fingerprint(down["objects"]),
                 "identity_file_sha256": native["identity_file_sha256"],
                 "reader_report_sha256": digest(supplied / "report.json"),
                 "source_order_sha256": digest(supplied / "source-order.json"),
                 "manifest_file_sha256": native["native_manifest_file_sha256"],
                 "manifest_sha256": report["manifest_sha256"], "recipe_sha256": RECIPE,
                 "get_receipt_sha256": digest(record / "volume-readback.json"),
                 "staging_sha256": digest(record / "staging.json"), "producer_code_sha256": stage["code_sha256"],
                 "collector_commit": stage["commit"], "release_sha256": stage["stage_release_sha256"],
                 "authorization_sha256": digest(record / "pilot-authorization.json"),
                 "verification_code_sha256": {n: digest(Path(__file__).with_name(n)) for n in
                                              ("audit_pilot_native.py", "pilot_observations.py", "pilot_receipts.py")}}
    stop, elapsed = time.time_ns(), time.monotonic_ns() - tick
    path = record / "native-audit-clock.json"
    if not path.exists():
        publish(path, {"evidence": immutable, "from_unix_ns": wall_start, "to_unix_ns": stop,
                       "monotonic_duration_ns": elapsed}, immutable=True)
    clock = read(path)
    require(clock["evidence"] == immutable and down["to_unix"] <= clock["from_unix_ns"] / NS
            <= clock["to_unix_ns"] / NS <= stop / NS and clock["monotonic_duration_ns"] > 0
            and abs(clock["to_unix_ns"] - clock["from_unix_ns"] - clock["monotonic_duration_ns"]) < NS,
            "first independent audit is unbound or precedes download")
    native.pop("audit_started_unix_ns")
    native.pop("audit_finished_unix_ns")
    return native, sources, report, clock, down, sub, terminal


def worker_evidence(record, down, sub, terminal, report, sources, native, issues):
    ctl = record / "control"
    try:
        slots = join_leases(ctl, record / "download", down)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        issues.append(f"unreconciled worker evidence: {exc}")
        return {}, None
    invocations, workers = {}, {}
    for slot, lease in slots.items():
        start, ret, ticket = lease["started"], lease["returned"], lease["ticket"]
        if ret is None or start is None or "result" not in ret:
            issues.append(f"{slot}: no successful returned collector outcome")
            continue
        result = ret["result"]
        inv, shard = result["invocation_id"], SHARDS[STAGES[slot][0]]
        result_file = record / "download/capture" / shard / "invocations" / inv / "end.json"
        if result.get("durable_end") is not True or not result_file.is_file():
            issues.append(f"{slot}: no durable collector end")
            continue
        require(inv not in invocations and read(result_file) == report["invocations"][inv] == result
                and result["shard"] == shard and result["queue_sha256"] == FROZEN[str(STAGES[slot][0])]
                and result["capture_id"] == down["capture_id"] and result["capture_recipe_sha256"] == RECIPE,
                "unbound collector invocation")
        if result["interrupt_after"] != STAGES[slot][2]:
            issues.append(f"{slot}: unapproved interruption pattern")
        require(start["requested_gpus"] == 4 and lease["call"].startswith("fc-")
                and isinstance(start["input_id"], str) and start["input_id"].strip() and lease["app"].startswith("ap-")
                and ticket["code_sha256"] == read(record / "staging.json")["code_sha256"],
                "unbound paid input, GPU count or code")
        recipe = capture_recipe()
        require(ticket["target_revision"] == recipe["target_revision"] and ticket["assets"] == recipe["assets"]
                and ticket["weights_evidence_sha256"] == recipe["weight_evidence_sha256"]
                and ticket["weights_id"].startswith("vo-") and ticket["weights_id"] != down["volume_id"],
                "paid lease did not bind target weights and assets")
        begin, end = decimal(ret["started"]), decimal(ret["finished"])
        t0, t1 = D(result["start_time_ns"]) / NS, D(result["end_time_ns"]) / NS
        # Float Unix timestamps in the wrapper have sub-microsecond resolution at this epoch.
        require(decimal(sub["utc_unix"]) <= decimal(ticket["created"]) <= begin + D(1)
                and begin - D(".000001") <= t0 <= t1 <= end + D(".000001")
                and end <= decimal(terminal["utc_unix"]) + D(1) and end > begin,
                "collector timeline outside paid worker, submission, or terminal bounds")
        if "expires" in ticket:
            require(end <= decimal(ticket["expires"]) + D(35), "worker ran beyond its ticket and tail")
        invocations[inv] = slot
        tids = [tid for tid, i in sources["accepted_turn_invocations"].items() if i == inv]
        if len(tids) != result["accepted_this_invocation"]:
            issues.append(f"{slot}: unexplained durable acceptance count")
        if slot != FIRST and result["status"] in {"blocked", "complete"} and (
            result["observed_committed_turns"] != report["shards"][shard]["retained_replies"]
        ):
            issues.append(f"{slot}: returned committed prefix differs from downloaded shard")
        positions = sum(native["records"][t]["positions"] for t in tids)
        workers[slot] = {
            "app_id": lease["app"], "call_id": lease["call"], "input_id": start["input_id"],
            "lease_id": ticket["lease_id"], "invocation_id": inv, "shard": shard, "weights_volume_id": ticket["weights_id"],
            "start_unix": str(begin), "end_unix": str(end), "function_seconds": str(end - begin),
            "collector_start_unix_ns": result["start_time_ns"], "collector_end_unix_ns": result["end_time_ns"],
            "status": result["status"], "accepted_turn_ids": tids, "retained_positions": positions,
            "enqueues": len(sources["enqueued_turns_by_invocation"].get(inv, [])),
            "positions_per_function_second": float(positions / (end - begin)),
            "observed_peak_shard_bytes": max(ret["peak_committed_shard_bytes"], result["observed_peak_shard_bytes"]),
            "observed_peak_private_spool_bytes": result["observed_peak_spool_bytes"],
        }
    if set(invocations) != set(report["invocations"]):
        issues.append("unmapped or extra collector invocation")
    if set(workers) != set(STAGES):
        issues.append("not all three authorized paid inputs produced bound timelines")
        return workers, None
    require(len({w["input_id"] for w in workers.values()}) == 3
            and len({w["lease_id"] for w in workers.values()}) == 3
            and len({w["weights_volume_id"] for w in workers.values()}) == 1
            and workers[LEFT]["app_id"] == workers[RIGHT]["app_id"] != workers[FIRST]["app_id"],
            "repeated input/lease or foreign phase App")
    f, l, r = workers[FIRST], workers[LEFT], workers[RIGHT]
    require(D(f["end_unix"]) <= min(D(l["start_unix"]), D(r["start_unix"])), "interrupt and resume overlap")
    overlap = max(D(0), min(D(l["end_unix"]), D(r["end_unix"])) - max(D(l["start_unix"]), D(r["start_unix"])))
    if overlap == 0:
        issues.append("no observed overlap of the two collection workers")
    if any(workers[s]["status"] not in {"complete", "blocked"} for s in (LEFT, RIGHT)):
        issues.append("deadline, storage limit, or unsuccessful collect invocation")
    return workers, overlap


def first_native_proof(record, mark, final_record):
    """Join the preserved first GET, one-record native seal and teacher report to the final native record."""
    snap = record / "independent-first"
    sample_dir = snap / "sample"
    tensor = sample_dir / "first.safetensors"
    intent_path = record / "control/first-tensor-read.intent.json"
    proof_path = snap / "proof.json"
    teacher_path = snap / "independent-first-reader.json"
    first_manifest = sample_dir / "native-capture.json"
    for path in (intent_path, proof_path, teacher_path, first_manifest, tensor):
        require(path.is_file() and path.resolve() == path and path.stat().st_nlink == 1,
                f"missing or aliased pre-resume evidence: {path.relative_to(record)}")
    intent = read(intent_path)
    require(type(intent["max_bytes"]) is int and 0 < intent["max_bytes"] <= FIRST_CONNECTOR_BYTES
            and intent == {"capture_id": mark["capture_id"], "call": mark["call"], "lease_id": mark["lease_id"],
                           "max_bytes": mark["tensor_bytes"], "original_sha256": mark["tensor_sha256"]},
            "first tensor read intent differs from the interrupted lease")
    require(tensor.stat().st_size == intent["max_bytes"] and digest(tensor) == intent["original_sha256"]
            and final_record["file_sha256"] == intent["original_sha256"], "pre-resume connector bytes differ from final tensor")
    original = read(proof_path)
    require(original == {k: v for k, v in mark.items() if k not in {"stopped", "first_native_proof", "first_native_read_sha256"}},
            "first transfer proof differs from pre-resume checkpoint")
    for rel, h in original["sibling_sha256"].items():
        file = snap / rel
        require(file.resolve().is_relative_to(snap) and file.is_file() and file.resolve() == file
                and file.stat().st_nlink == 1 and digest(file) == h, "first on-disk journal differs from sampled bytes")
    report = read(teacher_path)
    require(report == mark.get("first_native_proof") and digest(teacher_path) == mark.get("first_native_read_sha256"),
            "independent first-reader report differs from pre-resume checkpoint")
    require(report["passed"] is True and report["proof_source"] in (TARGET_TEACHER, FIXTURE_TEACHER)
            and (report["turn_id"], report["capture_id"], report["call"], report["tensor_sha256"]) ==
                (mark["turn_id"], mark["capture_id"], mark["call"], intent["original_sha256"]), "foreign or failed first teacher proof")
    manifest = read(first_manifest)
    require(manifest["records"] == [{**final_record, "file": tensor.name}] and manifest["capture_recipe_sha256"] == RECIPE,
            "first native seal does not describe the final record")
    final = read((snap / mark["marker_path"]).with_name("final.json"))
    prompt, ids = final["prompt_token_ids"], final["output_token_ids"]
    probes = final["native_logprobs"]
    validate_probes(probes, ids, len(prompt))
    reader = NativeCaptureReader(sample_dir, CANONICAL_ARMS["A"])
    try:
        sample = reader.read_sample(0)
        require(reader.manifest_sha256 == report["native_manifest_sha256"] and sample.record_id == mark["turn_id"]
                and list(sample.token_ids) == prompt + ids and sample.loss_mask == (0,) * len(prompt) + (1,) * len(ids),
                "first native reader seal, original IDs or fresh-position mask differs")
    finally:
        reader.close()
    require((report["first_input_excluded"], report["current_reply_positions"], report["first_row"], report["terminal_row"])
            == (len(prompt), len(ids), len(prompt) - 1, len(prompt) + len(ids) - 2)
            and len(report["probe_checks"]) == len(probes), "first teacher row or probe count differs")
    for check, probe in zip(report["probe_checks"], probes, strict=True):
        exact, tied, error = check["exact"], check["tied"], check["max_logprob_error"]
        require(type(check["row"]) is int and type(check["output_offset"]) is int and
                (check["row"], check["output_offset"]) == (probe["row"], probe["output_offset"])
                and type(exact) is bool and type(tied) is bool and exact != tied
                and type(error) in (int, float) and math.isfinite(error) and 0 <= error <= .25
                and (not tied or probe["top"][0]["logprob"] - probe["top"][1]["logprob"] <= .05),
                "invalid independent first teacher probe result")
    return {"source": report["proof_source"], "turn_id": mark["turn_id"], "capture_id": mark["capture_id"],
            "call_id": mark["call"], "lease_id": mark["lease_id"], "invocation_id": mark["invocation_id"],
            "original_volume_path": mark["tensor_path"], "local_sample_file": tensor.relative_to(record).as_posix(),
            "final_download_file": "download/" + mark["tensor_path"], "tensor_bytes": intent["max_bytes"],
            "tensor_sha256": intent["original_sha256"], "tensor_read_intent_sha256": digest(intent_path),
            "transfer_proof_sha256": digest(proof_path), "reader_report_sha256": digest(teacher_path),
            "first_native_manifest_sha256": report["native_manifest_sha256"], "first_manifest_file_sha256": digest(first_manifest),
            "probe_checks": report["probe_checks"], "prompt_positions_excluded": len(prompt), "current_reply_positions": len(ids)}


def recovered_marker(record, workers, down, native, sources):
    path = record / "control/before-resume-list.json"
    if FIRST not in workers or LEFT not in workers or not path.exists():
        return None
    mark = read(path)
    first = workers[FIRST]
    tid = mark["turn_id"]
    prefix = f"capture/shard-00/turns/{tid}/attempt-0001"
    marker = prefix + "/accepted.json"
    tensor = prefix + "/connector.safetensors"
    peek = read(record / "control/marker-read.intent.json")
    require(peek["lease_id"] == first["lease_id"] and peek["cap_bytes"] == 4 * 2**20, "foreign recovery-read intent")
    require(mark["capture_id"] == down["capture_id"] and mark["call"] == first["call_id"]
            and mark["lease_id"] == first["lease_id"] and mark["invocation_id"] == first["invocation_id"]
            and mark["marker_path"] == marker and mark["tensor_path"] == tensor and tid.endswith(":t0")
            and first["status"] == "interrupted" and first["accepted_turn_ids"] == [tid],
            "wrong original sampled recovery marker or paid input")
    names = set(mark["sibling_sha256"])
    invpath = f"capture/shard-00/invocations/{first['invocation_id']}"
    require(names == {marker, *(prefix + "/" + n for n in ("intent.json", "enqueued.json", "final.json")),
                      "capture/shard-00/owner.json", invpath + "/start.json", invpath + "/end.json"}
            and all(down["objects"][k]["sha256"] == h for k, h in mark["sibling_sha256"].items())
            and sum(down["objects"][k]["bytes"] for k in names) == mark["preresume_transfer_bytes"]
            and mark["preresume_transfer_bytes"] <= 4 * 2**20, "pre-resume sampled siblings changed")
    obj = down["objects"]
    end = read(record / "download" / (invpath + "/end.json"))
    require(end["accepted_this_invocation"] == end["observed_committed_turns"] == 1
            and read(record / "download" / marker) == mark["marker"]
            and obj[marker]["sha256"] == mark["marker_sha256"]
            and obj[tensor] == {"sha256": mark["tensor_sha256"], "bytes": mark["tensor_bytes"]}
            and mark["marker"]["file_sha256"] == native["records"][tid]["file_sha256"] == mark["tensor_sha256"]
            and "capture/" + native["records"][tid]["file"] == tensor, "recovered original tensor differs")
    if "accepted_by_invocation" in mark["marker"] or "accepted_events" in end:
        event = {"turn_id": tid, "attempt": str(Path(prefix).relative_to("capture/shard-00")),
                 "marker_sha256": mark["marker_sha256"]}
        resume = read(record / "download/capture/shard-00/invocations" / workers[LEFT]["invocation_id"] / "end.json")
        require(mark["marker"]["accepted_by_invocation"] == first["invocation_id"] and end["accepted_events"] == [event]
                and event in resume["prior_committed_events"] and event in resume["observed_committed_events"]
                and event not in resume["accepted_events"] + resume["recovered_events"], "recovery publisher or prior events changed")
    stopped = mark["stopped"]
    app = first["app_id"]
    require(set(stopped) == {app} and stopped[app]["app_id"] == app and stopped[app]["state"] == "stopped"
            and int(stopped[app]["tasks"]) == 0 and stopped[app]["description"] == RUN + "-interrupt",
            "first App not independently confirmed stopped before resume")
    stop_at = utc(stopped[app]["stopped_at"]).timestamp()
    require(float(first["end_unix"]) - 1 <= stop_at
            <= min(float(workers[k]["start_unix"]) for k in (LEFT, RIGHT) if k in workers) + 1,
            "provider stop outside the pre-resume boundary")
    by_inv = sources["enqueued_turns_by_invocation"]
    require([k for k, v in by_inv.items() for t in v if t == tid] == [first["invocation_id"]]
            and tid not in sources["multiple_attempt_turns"] and tid not in sources["uncertain_attempt_turns"]
            and sources["accepted_turn_invocations"][tid] == first["invocation_id"]
            and sum(k.startswith(f"capture/shard-00/turns/{tid}/") and k.endswith("/accepted.json") for k in obj) == 1,
            "recovered turn was re-enqueued, unaccounted, or accepted twice")
    manifest = read(record / "download/capture/native-capture.json")
    record_row, = (r for r in manifest["records"] if r["record_id"] == tid)
    teacher = first_native_proof(record, mark, record_row)
    return {"turn_id": tid, "path": marker, "sha256": mark["marker_sha256"], "tensor_sha256": mark["tensor_sha256"],
            "before_resume_sha256": digest(path), "original_call": first["call_id"],
            "original_invocation": first["invocation_id"], "resume_invocation": workers[LEFT]["invocation_id"],
            "engine_enqueues": 1, "post_resume_engine_enqueues": 0, "durable_acceptances": 1, "independent_first_native": teacher,
            "provider_granularity": "App/resource/hour; no per-turn dollar line exists."}


def storage_metrics(down, sources, workers):
    objects = down["objects"]
    by_shard = {}
    for s in SHARDS:
        files = {k: v for k, v in objects.items() if k.startswith("capture/" + s + "/")}
        on_volume = sum(x["bytes"] for x in files.values())
        counts = sources["shard_counts"][s]
        require(on_volume == counts["downloaded_shard_bytes"], "wrong measured shard footprint")
        own = [w for w in workers.values() if w["shard"] == s]
        by_shard[s] = {
            "downloaded_bytes": on_volume, "retained_tensor_bytes": counts["retained_tensor_bytes"],
            "partial_bytes_at_get": sum(x["bytes"] for k, x in files.items() if k.endswith(".partial")),
            "observed_peak_shard_bytes": max([counts["observed_peak_shard_bytes"]] +
                                             [w["observed_peak_shard_bytes"] for w in own]),
            "sampled_peak_private_spool_bytes": max((w["observed_peak_private_spool_bytes"] for w in own), default=0),
        }
    metadata = down["bytes"] - sum(s["downloaded_bytes"] for s in by_shard.values())
    return {"shards": by_shard, "all_downloaded_volume_bytes": down["bytes"], "shared_and_lease_bytes": metadata,
            "sum_of_individual_volume_high_water_bytes_including_shared": metadata +
            sum(s["observed_peak_shard_bytes"] for s in by_shard.values()),
            "sum_of_sampled_spool_high_water_bytes": sum(s["sampled_peak_private_spool_bytes"] for s in by_shard.values()),
            "peak_method": "Shard scans include mounted orphans, sparse logical lengths and in-flight copies. "
            "Sum of individual maxima, not a simultaneous measurement. Private spool sampling may miss a burst."}


def observe(record, queues, *, ledger=None, batch=None, capture_only=False):
    from pilot_projection import forecast, frozen_reserve

    record, queues = record.resolve(strict=True), queues.resolve(strict=True)
    if not capture_only:
        for name in ("step-5-projection.json", "verified-observations.json", "partial-observations.json"):
            archive_current(record, name)
    native, sources, report, clock, down, sub, terminal = capture_audit(record, queues)
    if capture_only:
        return clock, None
    issues = []
    workers, overlap = worker_evidence(record, down, sub, terminal, report, sources, native, issues)
    marker = recovered_marker(record, workers, down, native, sources)
    if marker is None:
        issues.append("missing controlled recovery proof")
    if terminal["kind"] != "workers_returned" or report["status"] != "complete" or not report["calibration_complete"]:
        issues.append("partial calibration or non-success terminal decision")
    if [len(sources["attempted_family_ids"][s]) for s in SHARDS] != [100, 100]:
        issues.append("not exactly 100 + 100 distinct attempted families")
    if (sources["multiple_attempt_turns"] or sources["uncertain_attempt_turns"] or
            set(sources["source_states"]) - SETTLED_TURNS or sources["counts"]["unknown_outcome_attempts"]):
        issues.append("unknown, unfinished, or replayed source work")
    if not native["short_inputs"] or not native["long_inputs"] or not native["compatible_successors"]:
        issues.append("missing retained short/long inputs or accepted multi-turn history")
    if not native["retained_positions"]:
        issues.append("zero independently retained positions")
    bill = None
    if ledger is not None and (record / "pilot-billing-latest.json").is_file():
        bill = verify_settlement(record, ledger)
        require(bill["capture_id"] == down["capture_id"] and bill["volume_id"] == down["volume_id"]
                and bill["volume_readback_sha256"] == digest(record / "volume-readback.json"), "foreign billing receipt")
        if not bill["settled"]:
            issues.extend(bill["pending"])
        if marker is not None:
            teacher = marker["independent_first_native"]
            if teacher["source"] == FIXTURE_TEACHER and bill["source"] != "offline-fixture":
                issues.append("synthetic teacher evidence cannot qualify a provider-backed pilot")
            first_read = bill["transfer_exposure"]["reads"]["pre_resume_connector"]
            evidence = bill["transfer_exposure"]["bound_evidence_sha256"]
            require(first_read["status"] == "complete" and first_read["logical_bytes_or_bound"] == teacher["tensor_bytes"]
                    and evidence["independent-first/independent-first-reader.json"] == teacher["reader_report_sha256"]
                    and evidence["control/first-tensor-read.intent.json"] == teacher["tensor_read_intent_sha256"],
                    "first transfer cost not bound to native proof")
            first_app = workers[FIRST]["app_id"]
            before = read(record / "control/before-resume-list.json")["stopped"][first_app]
            if before.get("stopped_at") != bill["apps"].get(first_app, {}).get("stopped_at"):
                issues.append("pre-resume and final provider stop timestamps differ")
    else:
        issues.append("no ledger-backed provider settlement")
    reserve = frozen_reserve(batch, sources["attempted_family_ids"], queues) if batch else None
    if not reserve:
        issues.append("no authenticated remaining train reserve")
    function_s = sum((D(w["function_seconds"]) for w in workers.values()), D(0))
    wall = D(clock["to_unix_ns"]) / NS - decimal(sub["utc_unix"])
    measured = {"submit_unix": sub["utc_unix"], "get_start_unix": down["from_unix"], "get_end_unix": down["to_unix"],
                "independent_audit_start_unix_ns": clock["from_unix_ns"], "verification_finished_unix_ns": clock["to_unix_ns"],
                "independent_audit_seconds": clock["monotonic_duration_ns"] / NS,
                "submit_through_verification_wall_seconds": str(wall), "worker_timelines": workers,
                "known_worker_function_seconds": str(function_s), "collector_pair_overlap_seconds": str(overlap) if overlap is not None else None,
                "positions_per_verified_wall_second": float(native["retained_positions"] / wall)}
    if bill:
        measured["paid_4xh200_worker_seconds"] = bill["paid_equivalent_worker_seconds"]
    observed = {
        "schema": "fixed-200-observations-v2", "run_id": RUN, "evidence": clock["evidence"],
        "reader_status": report["status"], "recipe": capture_recipe(), "terminal_kind": terminal["kind"], "independent_native": native,
        "source_accounting": sources, "recovery": marker, "timing": measured, "storage": storage_metrics(down, sources, workers),
        "finance": bill, "billing_sha256": digest(record / "pilot-billing-latest.json") if bill else None,
        "reserve": reserve, "eligibility_failures": sorted(set(issues)),
        "status": "measured_ineligible" if issues else "qualified", "ten_worker_authorized": False,
        "next_decision": ("Stop and preserve the paid prefix. Settle outstanding charges and review missing "
                          "evidence before requesting any new work." if issues else
                          "Review the measured forecast and request a separate decision."),
    }
    if issues:
        publish(record / "partial-observations.json", observed)
        return observed, None
    publish(record / "verified-observations.json", observed)
    result = forecast(observed)
    result["verified_observations_sha256"] = digest(record / "verified-observations.json")
    publish(record / "step-5-projection.json", result)
    return observed, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("queues_dir", type=Path)
    p.add_argument("--ledger", type=Path)
    p.add_argument("--batch", type=Path)
    p.add_argument("--capture-only", action="store_true")
    args = p.parse_args()
    if not args.capture_only and (not args.ledger or not args.batch):
        p.error("supply --ledger and --batch for accounting, or --capture-only to timestamp readback")
    obs, forecast_result = observe(args.record, args.queues_dir, ledger=args.ledger, batch=args.batch,
                                   capture_only=args.capture_only)
    if args.capture_only:
        print("Verified native readback clock:", args.record / "native-audit-clock.json")
    else:
        print(json.dumps({"status": obs["status"], "failures": obs["eligibility_failures"],
                          "projection": str(args.record / "step-5-projection.json") if forecast_result else None}))
    return 0 if args.capture_only or forecast_result else 2


if __name__ == "__main__":
    raise SystemExit(main())
