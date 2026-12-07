"""Book an exported provider statement against the fixed pilot. This CLI is offline."""

import argparse
import fcntl
import hashlib
import json
import os
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal as D
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID

from pilot_limits import EGRESS_RATE, FIRST_CONNECTOR_BYTES, VOLUME_RATE, STAGES, priced_pilot
from pilot_receipts import PHASES, join_leases

RUN = "batch001-first200-native-calibration-v2"
EXPERIMENT = "glm53-arm-a-combined-capture"
HOLD = RUN + "-unposted-charges"
CAP, CUMULATIVE, GPU_RATE, GIB = D("108"), D("148.59"), D(".001386"), 2**30
FROZEN = {"0": "1b55787914243907feef118d0e788d6c16fdd5bf6d032accbd6d636282c8d65b",
          "1": "2dc98fc891a4015c3d3e75538b3731a1d480620c957a1e1bb3f310a3be5a0e21"}
CATEGORIES = ("gpu", "cpu_ram", "storage", "egress", "unclassified")
LATE_PREFIX = RUN + "-posted-"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decimal(value):
    result = D(str(value))
    require(result.is_finite() and result >= 0, "invalid nonnegative amount or timestamp")
    return result


def utc(value, *, naive=False):
    timestamp = datetime.fromisoformat(value)
    if naive and timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=UTC)
    require(timestamp.tzinfo is not None, "timestamp missing timezone")
    return timestamp.astimezone(UTC)


def read(path):
    def unique(pairs):
        data = dict(pairs)
        require(len(data) == len(pairs), f"duplicate JSON field in {path}")
        return data

    def invalid(value):
        raise ValueError(f"nonfinite JSON in {path}: {value}")

    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
            f"expected an unaliased file: {path}")
    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=invalid)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def publish(path, obj, *, immutable=False):
    """Replace a complete JSON atomically, or install a byte-identical immutable event once."""
    data = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    if path.exists() and path.read_bytes() == data:
        return
    with NamedTemporaryFile(dir=path.parent, prefix=".accounting-", delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            if immutable:
                os.link(temp, path)
            else:
                temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def archive_current(record, name):
    path = record / name
    if path.exists():
        history = record / "accounting-history"
        history.mkdir(exist_ok=True)
        path.replace(history / (path.stem + "-" + digest(path) + ".json"))


def scope(record):
    from pilot_replacement_transaction import verify_live_scope
    verify_live_scope(record, Path(__file__).resolve().parent)
    ctl = record / "control"
    vol, auth = read(ctl / "volume.json"), read(record / "pilot-authorization.json")
    op = read(record / "operator-pilot-budget.json")
    sub, terminal = read(ctl / "submit.intent.json"), read(ctl / "terminal-decision.json")
    require(sub["run_id"] == auth["run_id"] == RUN and sub["no_wave"] is True
            and auth["full_wave_authorized"] is False and terminal["ten_worker_calls"] == 0
            and terminal["kind"] in {"workers_returned", "stopped_partial_after_errors",
                                     "deliberately_stopped_partial"}, "foreign pilot or phase")
    require(decimal(op["limit_usd"]) == CAP and decimal(op["new_cumulative_ceiling_usd"]) == CUMULATIVE
            and op["ten_worker_approval"] is False and auth["limits"] == priced_pilot()
            and auth["operator_budget_sha256"] == digest(record / "operator-pilot-budget.json")
            and auth["queues"] == FROZEN, "unapproved pilot accounting scope")
    require(str(UUID(vol["capture_id"])) == vol["capture_id"] and UUID(vol["capture_id"]).version == 4
            and vol["id"].startswith("vo-"), "invalid UUID or Volume ID")
    return vol, auth, sub, terminal


def lease_evidence(record, provider_apps):
    ctl, pending = record / "control", []
    volume, auth, submit, terminal = scope(record)
    parts = [p for p in ctl.iterdir() if p.is_dir()]
    require(all(p.name in PHASES for p in parts), "unexpected paid phase")
    apps, intents = {}, {}
    for folder in parts:
        phase = read(folder / "phase.intent.json")
        require(phase["approved_run"] == RUN and phase["code_sha256"] == auth["code_sha256"]
                and phase["volume_id"] == volume["id"] and set(phase["slots"]) == PHASES[folder.name]
                and len(phase["slots"]) == len(PHASES[folder.name]), "foreign phase intent")
        p = folder / "app.json"
        if p.exists():
            app = read(p)
            require(app["volume_id"] == volume["id"] and app["app"].startswith("ap-")
                    and app["app"] not in apps, "ambiguous paid App")
            apps[app["app"]] = folder.name
        else:
            pending.append(f"{folder.name}: missing App acknowledgement")
        for path in folder.glob("*.intent.json"):
            if path.name == "phase.intent.json":
                continue
            ticket = read(path)
            slot = path.name.removesuffix(".intent.json")
            require(slot in PHASES[folder.name] and slot == ticket["slot"]
                    and ticket["run_id"] == RUN and ticket["volume_id"] == volume["id"]
                    and ticket["capture_id"] == volume["capture_id"]
                    and ticket["queue_sha256"] == FROZEN[str(STAGES[slot][0])]
                    and ticket["code_sha256"] == auth["code_sha256"], "unbound lease intent")
            intents[slot] = ticket
        for suffix in (".call.json", ".result.json"):
            require(all(p.name.removesuffix(suffix) in intents for p in folder.glob("*" + suffix)),
                    "unclaimed function-call or return receipt")
    for row in provider_apps:
        for phase in PHASES:
            if row.get("description") == f"{RUN}-{phase}" and row["app_id"] not in apps:
                apps[row["app_id"]] = phase
                pending.append(f"{row['app_id']}: provider App lacks local identity")
    down_file = record / "volume-readback.json"
    down = read(down_file) if down_file.exists() else None
    slots = {}
    if down is None:
        pending.append("no completed readback; transfer and lease outcomes unresolved")
    else:
        require(down["run"] == RUN and down["volume_id"] == volume["id"]
                and down["capture_id"] == volume["capture_id"] and down["queues"] == FROZEN
                and 0 < down["bytes"] <= 32 * GIB
                and down["bytes"] == sum(x["bytes"] for x in down["objects"].values()),
                "unbound readback in billing")
        try:
            slots = join_leases(ctl, record / "download", down)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            pending.append(f"lease join: {exc}")
    if set(slots) != set(intents):
        pending.append("not every paid intent joined a function call")
    if len({t["lease_id"] for t in intents.values()}) != len(intents):
        pending.append("repeated lease ID")
    inputs = [s["started"]["input_id"] for s in slots.values() if s["started"]]
    if len(inputs) != len(set(inputs)):
        pending.append("repeated provider input ID")
    for slot, s in slots.items():
        if (s["ticket"]["slot"] != slot or s["ticket"] != intents[slot]
                or s["ticket"]["app_id"] not in apps):
            pending.append(f"{slot}: joined lease does not belong to the approved phase")
        if s["returned"] is None:
            pending.append(f"{slot}: paid call lacks a worker return; runtime uncertain")
    return volume, submit, terminal, apps, intents, slots, down, pending


def charge_category(resource, is_volume):
    name = resource.strip().casefold()
    if name == "h200" and not is_volume:
        return "gpu"
    if name in {"cpu", "memory"} and not is_volume:
        return "cpu_ram"
    if name == "network egress":
        return "egress"
    if is_volume and name in {"volume", "volumes", "volume v2", "volumes v2", "storage", "volume storage",
                              "volume v2 storage", "volume storage (v2)", "volume storage v2", "storage (volume v2)"}:
        return "storage"
    return "unclassified"


def charge_totals(rows, volume_id):
    totals = dict.fromkeys(CATEGORIES, D(0))
    for row in rows:
        key = charge_category(row["resource"], row["object_id"] == volume_id)
        totals[key] += decimal(row["cost"])
    return totals


def bucket(row):
    return (row["object_id"], utc(row["interval_start"], naive=True), row["resource"])


def transfer_exposure(record, volume, down, intents, pending):
    """Price each distinct transfer once; a missing completion never makes an attempted read free."""
    ctl = record / "control"
    folder = record / "independent-first"
    marker_intent = ctl / "marker-read.intent.json"
    tensor_intent = ctl / "first-tensor-read.intent.json"
    marker = ctl / "before-resume-list.json"
    original = folder / "proof.json"
    sample = folder / "sample/first.safetensors"
    evidence = {}
    for path in (marker_intent, tensor_intent, original, marker, folder / "independent-first-reader.json"):
        if path.is_file():
            require(path.resolve() == path and path.stat().st_nlink == 1, "aliased first-read evidence")
            evidence[path.relative_to(record).as_posix()] = digest(path)
    ticket = intents.get("shard0-prove-recovery", {})
    ack_path = ctl / "interrupt/shard0-prove-recovery.call.json"
    call_id = read(ack_path)["call"] if ack_path.is_file() else None
    marked = read(marker) if marker.is_file() else None
    before = read(original) if original.is_file() else None
    claim = read(tensor_intent) if tensor_intent.is_file() else None
    has_marker_work = marker_intent.is_file() or folder.exists() or marked is not None or claim is not None
    has_tensor_work = claim is not None or sample.exists() or before is not None or marked is not None
    journal_cap, uuid_cap = 4 * 2**20, 1023  # The host rejects a UUID read of 1,024 bytes.
    journal_bytes = uuid_bytes = tensor_bytes = local_bytes = 0
    uuid_completed = journal_completed = tensor_completed = False
    if has_marker_work:
        if not marker_intent.is_file() or read(marker_intent) != {
            "lease_id": ticket.get("lease_id"), "cap_bytes": journal_cap
        }:
            pending.append("pre-resume UUID/journal reads lack their bound intent")
        # The host creates this directory only after matching the original UUID bytes and SHA.
        uuid_completed = folder.is_dir() and folder.resolve() == folder
        uuid_bytes = uuid_cap
        if uuid_completed:
            actual = down["objects"]["capture/calibration-run.json"] if down else None
            if actual and actual["sha256"] == volume["identity_sha256"] and 0 < actual["bytes"] <= uuid_cap:
                uuid_bytes = actual["bytes"]
            else:
                canonical_root = canonical({"capture_id": volume["capture_id"]}) + b"\n"
                if hashlib.sha256(canonical_root).hexdigest() == volume["identity_sha256"]:
                    uuid_bytes = len(canonical_root)
                else:
                    uuid_completed = False
        journal_bytes = journal_cap
        mark = before if before is not None else marked
        if mark and mark.get("capture_id") == volume["capture_id"] and mark.get("lease_id") == ticket.get("lease_id"):
            siblings = mark["sibling_sha256"]
            if (len(siblings) == 7 and all((folder / k).resolve().is_relative_to(folder)
                    and (folder / k).is_file() and (folder / k).resolve() == (folder / k)
                    and (folder / k).stat().st_nlink == 1 and digest(folder / k) == h for k, h in siblings.items())):
                n = sum((folder / k).stat().st_size for k in siblings)
                if 0 < n == mark["preresume_transfer_bytes"] <= journal_cap:
                    journal_bytes, journal_completed = n, True
        if not (uuid_completed and journal_completed):
            pending.append("pre-resume UUID or journal transfer incomplete; retain its byte bound")
    if has_tensor_work:
        tensor_bytes = FIRST_CONNECTOR_BYTES
        if (claim is not None and type(claim.get("max_bytes")) is int and 0 < claim["max_bytes"] <= FIRST_CONNECTOR_BYTES
                and claim["capture_id"] == volume["capture_id"] and claim["lease_id"] == ticket.get("lease_id")
                and claim["call"] == call_id and isinstance(claim["original_sha256"], str) and len(claim["original_sha256"]) == 64):
            tensor_bytes = claim["max_bytes"]
            if sample.is_file() and sample.resolve() == sample and sample.stat().st_nlink == 1:
                local_bytes = sample.stat().st_size
                tensor_completed = local_bytes == tensor_bytes and digest(sample) == claim["original_sha256"]
            if before is not None and (before["tensor_bytes"], before["tensor_sha256"]) != (tensor_bytes, claim["original_sha256"]):
                tensor_completed, tensor_bytes = False, FIRST_CONNECTOR_BYTES
        if not tensor_completed:
            pending.append("pre-resume connector transfer lacks complete bound bytes; retain its full read allowance")
    def item(n, attempted, complete):
        return {"logical_bytes_or_bound": n, "status": "complete" if complete else "bounded" if attempted else "not_attempted"}
    reads = {"final_volume_get": item(down["bytes"] if down else 32 * GIB, True, down is not None),
             "pre_resume_uuid": item(uuid_bytes, has_marker_work, uuid_completed),
             "pre_resume_journal": item(journal_bytes, has_marker_work, journal_completed),
             "pre_resume_connector": {**item(tensor_bytes, has_tensor_work, tensor_completed), "bytes_on_local_disk": local_bytes}}
    total = sum(x["logical_bytes_or_bound"] for x in reads.values())
    return {"reads": reads, "bound_evidence_sha256": evidence, "logical_bytes_or_bound": total,
            "max_sdk_attempts_per_get": 5, "egress_usd_per_gib": str(EGRESS_RATE),
            "egress_ceiling_usd": str(D(total) * 5 * EGRESS_RATE / GIB)}


def inspect_export(record, export):
    """Join the full hourly object/resource rows and keep ambiguous work chargeable."""
    discovered = list(export["apps"]) + [
        {"app_id": r["object_id"], "description": r.get("description")}
        for r in export["billing_rows"] if r["object_id"].startswith("ap-")]
    vol, sub, terminal, apps, intents, slots, down, pending = lease_evidence(record, discovered)
    require(export["source"] in {"modal-billing-report", "offline-fixture"}
            and (export["run_id"], export["volume_id"], export["capture_id"]) ==
            (RUN, vol["id"], vol["capture_id"]), "foreign provider export")
    as_of = utc(export["as_of_utc"])
    begin, end = utc(export["period_start_utc"]), utc(export["period_end_utc"])
    require(all(x.minute == x.second == x.microsecond == 0 for x in (begin, end)),
            "billing export must cover full UTC hours")
    require(begin.timestamp() <= sub["utc_unix"] <= terminal["utc_unix"] <= as_of.timestamp()
            and begin <= as_of <= end and as_of.timestamp() <= datetime.now(UTC).timestamp() + 1
            and (not down or down["to_unix"] <= as_of.timestamp()), "incomplete provider export interval")
    states = {r["app_id"]: r for r in export["apps"] if r["app_id"] in apps}
    require(len(states) == sum(r["app_id"] in apps for r in export["apps"]), "duplicate App status")
    if set(states) != set(apps) or not apps:
        pending.append("missing provider App status")
    for app, row in states.items():
        if (row["description"] != RUN + "-" + apps[app] or row["state"] != "stopped"
                or int(row["tasks"]) != 0):
            pending.append(f"{app}: provider did not confirm this named App stopped with zero tasks")
    rows = sorted((r for r in export["billing_rows"] if r["object_id"] in {*apps, vol["id"]}),
                  key=bucket)
    require(len({bucket(r) for r in rows}) == len(rows), "duplicate provider billing bucket")
    for r in rows:
        require(r.get("environment", r.get("environment_name")) == "main"
                and begin <= bucket(r)[1] <= as_of and bucket(r)[1] < end, "wrong billing bucket scope")
        require(bucket(r)[1].minute == bucket(r)[1].second == bucket(r)[1].microsecond == 0,
                "expected hourly resource rows")
        if r["object_id"] in apps:
            require(r["description"] == RUN + "-" + apps[r["object_id"]], "foreign App charge")
    totals = charge_totals(rows, vol["id"])
    if totals["unclassified"]:
        pending.append("unclassified published resource; amount booked, classification pending")
    app_cost = Counter()
    for r in rows:
        app_cost[r["object_id"], r["resource"]] += decimal(r["cost"])
    for app in apps:
        if not all(app_cost[app, r] > 0 for r in ("CPU", "Memory", "H200")):
            pending.append(f"{app}: incomplete published compute resources")
        elapsed = sum((decimal(s["returned"]["finished"]) - decimal(s["returned"]["started"])
                       for s in slots.values() if s["app"] == app and s["returned"]), D(0))
        # Hourly rows round individual resource charges to eight decimal places.
        gpu_buckets = sum(r["object_id"] == app and r["resource"] == "H200" for r in rows)
        if app_cost[app, "H200"] + D("0.00000001") * gpu_buckets < elapsed * 4 * GPU_RATE:
            pending.append(f"{app}: GPU rows do not cover the observed function-seconds")
    if down is not None:
        get_receipt = read(record / "control/readback.intent.json")
        require((get_receipt["volume_id"], get_receipt["capture_id"]) == (vol["id"], vol["capture_id"])
                and terminal["utc_unix"] <= get_receipt["utc_unix"] <= down["from_unix"] <= down["to_unix"]
                and get_receipt["authorization_sha256"] == digest(record / "pilot-authorization.json"),
                "unbound or contradictory billing readback intent")
        get_states = get_receipt["stopped_apps"]
        if set(get_states) != set(apps) or any(
            r["app_id"] != app or r["state"] != "stopped" or int(r["tasks"]) != 0
            or utc(r["stopped_at"]).timestamp() > down["from_unix"] + 1
            or r["stopped_at"] != states.get(app, {}).get("stopped_at")
            for app, r in get_states.items()
        ):
            pending.append("get lacks stopped status for every provider App")
    # A readback failure may have moved bytes even when no immutable byte count was returned.
    gib = D(down["bytes"]) / GIB if down else D(32)
    transfers = transfer_exposure(record, vol, down, intents, pending)
    monthly = gib * VOLUME_RATE
    lease_rows = {}
    for k, ticket in sorted(intents.items()):
        joined = slots.get(k, {})
        call = record / "control" / ("interrupt" if k in PHASES["interrupt"] else "collect") / (k + ".call.json")
        lease_rows[k] = {"ticket": ticket, "call_id": read(call)["call"] if call.is_file() else None,
                         "started": joined.get("started"), "returned": joined.get("returned")}
    limits = read(record / "pilot-authorization.json")["limits"]
    reserved = decimal(limits.get("reservation_usd", limits["proposed_hard_cap_usd"]))
    require(0 < reserved <= CAP, "reservation outside approved pilot ceiling")
    return {
        "run_id": RUN, "capture_id": vol["capture_id"], "volume_id": vol["id"],
        "source": export["source"], "as_of_utc": export["as_of_utc"],
        "period_start_utc": export["period_start_utc"], "period_end_utc": export["period_end_utc"],
        "provider_rows": rows, "provider_row_digest": fingerprint(rows),
        "app_ids": sorted(apps), "apps": states, "leases": lease_rows,
        "published_by_object_resource_usd": {
            obj: {r: str(v) for (o, r), v in sorted(app_cost.items()) if o == obj}
            for obj in sorted({*apps, vol["id"]})},
        "published_by_category_usd": {k: str(v) for k, v in totals.items()},
        "published_compute_usd": str(totals["gpu"] + totals["cpu_ram"]),
        "published_app_usd": str(sum((v for (o, _), v in app_cost.items() if o in apps), D(0))),
        "published_volume_usd": str(sum((v for (o, _), v in app_cost.items() if o == vol["id"]), D(0))),
        "published_total_usd": str(sum(totals.values())), "volume_gib": str(gib),
        "footprint_measured": down is not None, "nominal_month_storage_usd": str(monthly),
        "transfer_exposure": transfers, "readback_and_peek_egress_ceiling_usd": transfers["egress_ceiling_usd"],
        "peek_logical_bytes_or_bound": transfers["logical_bytes_or_bound"] - transfers["reads"]["final_volume_get"]["logical_bytes_or_bound"],
        "paid_equivalent_worker_seconds": str(totals["gpu"] / (4 * GPU_RATE)),
        "volume_readback_sha256": digest(record / "volume-readback.json") if down else None,
        "authorization_sha256": digest(record / "pilot-authorization.json"),
        "terminal_decision_sha256": digest(record / "control/terminal-decision.json"),
        "run_cap_usd": str(CAP), "original_reservation_usd": str(reserved), "cumulative_cap_usd": str(CUMULATIVE),
        "pending": sorted(set(pending)), "settled": not pending, "no_ten_worker_launch": True,
    }


def book_statement(data, statement, auth_digest, actual_ledger_digest):
    """Atomically substitute posted deltas and an allowance for the original reservation."""
    require(data["experiment_id"] == EXPERIMENT and decimal(data["cap_usd"]) == CUMULATIVE,
            "wrong ledger experiment or approved ceiling")
    prev = data.get("fixed_200_accounting")
    reservations = data["reservations"]
    txns = [t for t in data["completed_runs"] if t["run_id"] == RUN or t["run_id"].startswith(LATE_PREFIX)]
    totals = {k: decimal(v) for k, v in statement["published_by_category_usd"].items()}
    footprint = decimal(statement["volume_gib"]) if statement["footprint_measured"] else D(0)
    reserved = decimal(statement["original_reservation_usd"])
    if prev is None:
        require(auth_digest == actual_ledger_digest and not txns and set(reservations) == {RUN}
                and decimal(reservations[RUN]["estimated_usd"]) == reserved, "missing original authorized reservation")
        previous = dict.fromkeys(CATEGORIES, D(0))
        previous_gib = D(0)
    else:
        require(all(prev[k] == statement[k] for k in
                    ("capture_id", "volume_id", "authorization_sha256", "source"))
                and utc(prev["as_of_utc"]) <= utc(statement["as_of_utc"]),
                "foreign or stale settlement")
        require(set(t["run_id"] for t in txns) == set(prev["bookings"]) and RUN not in reservations
                and len(txns) == len(prev["bookings"]), "unreconciled ledger bookings")
        previous = {k: sum((decimal(t[k + "_usd"]) for t in txns), D(0)) for k in CATEGORIES}
        require(previous == {k: decimal(v) for k, v in prev["totals"].items()}
                and ((HOLD in reservations) == (decimal(prev["hold_usd"]) > 0))
                and decimal(reservations.get(HOLD, {}).get("estimated_usd", 0)) == decimal(prev["hold_usd"]),
                "pilot allowance or booked amounts changed outside reconciliation")
        old_buckets = {bucket(r): decimal(r["cost"]) for r in prev["rows"]}
        new_buckets = {bucket(r): decimal(r["cost"]) for r in statement["provider_rows"]}
        require(all(key in new_buckets and new_buckets[key] >= old for key, old in old_buckets.items()),
                "provider removed or reduced a prior bucket; preserve allowance for manual reconciliation")
        previous_gib = decimal(prev["storage_gib_booked"])
        require(footprint >= previous_gib, "previous measured storage disappeared")
    changes = {k: totals[k] - previous[k] for k in CATEGORIES}
    require(all(v >= 0 for v in changes.values()), "negative provider delta")
    posted = sum(totals.values())
    # The ledger already holds one nominal month for the measured physical footprint.
    held = max(D(0), reserved - posted - footprint * VOLUME_RATE)
    spill = posted + footprint * VOLUME_RATE > reserved
    if spill:
        statement["pending"].append("published spend plus booked monthly storage exceeds the reserved pilot envelope")
        statement["settled"] = False
    reservations.pop(RUN, None)
    if held:
        reservations[HOLD] = {
            "stage": "stage_4", "estimated_usd": str(held), "timeout_seconds": 0,
            "reserved_at": (prev or {}).get("hold_since", statement["as_of_utc"]),
            "purpose": "unposted pilot charges only; not an allocation",
        }
    else:
        reservations.pop(HOLD, None)
    if sum(changes.values()) > 0 or footprint != previous_gib or not txns:
        key = RUN if not txns else LATE_PREFIX + fingerprint([statement["provider_rows"], str(footprint)])
        require(key not in {r["run_id"] for r in data["completed_runs"]}, "duplicate adjustment key")
        row = {"run_id": key, "recorded_at": statement["as_of_utc"],
               "elapsed_seconds": float(changes["gpu"] / (4 * GPU_RATE)),
               "storage_gib": float(footprint - previous_gib),
               **{k + "_usd": str(v) for k, v in changes.items()}}
        data["completed_runs"].append(row)
        txns.append(row)
        data["spent_usd"] = float(decimal(data["spent_usd"]) + sum(changes.values()))
        data["storage_gib"] = float(decimal(data["storage_gib"]) + footprint - previous_gib)
    reserve_total = sum((decimal(r["estimated_usd"]) for r in reservations.values()), D(0))
    projected = decimal(data["spent_usd"]) + decimal(data["storage_gib"]) * VOLUME_RATE + reserve_total
    if projected > CUMULATIVE + D(".00000001"):
        statement["pending"].append("published liabilities exceed the cumulative ceiling; stop")
        statement["settled"] = False
    # An App's own egress is not evidence that the host's Volume get was billed.
    volume_egress = sum((decimal(r["cost"]) for r in statement["provider_rows"]
                         if r["object_id"] == statement["volume_id"]
                         and charge_category(r["resource"], True) == "egress"), D(0))
    outstanding = max(D(0), decimal(statement["readback_and_peek_egress_ceiling_usd"]) - volume_egress)
    if outstanding > held:
        statement["pending"].append("remaining allowance cannot cover bounded unpublished transfer")
        statement["settled"] = False
    statement.update(bookings=[t["run_id"] for t in txns], storage_gib_booked=str(footprint),
                     unposted_allowance_usd=str(held), allowance_id=HOLD if held else None,
                     outstanding_transfer_estimate_usd=str(outstanding),
                     cumulative_spent_usd=str(data["spent_usd"]), cumulative_reserved_usd=str(reserve_total),
                     ledger_estimated_month_storage_usd=str(decimal(data["storage_gib"]) * VOLUME_RATE),
                     cumulative_headroom_after_reserves_usd=str(CUMULATIVE - projected))
    data["fixed_200_accounting"] = {
        **{k: statement[k] for k in ("capture_id", "volume_id", "authorization_sha256", "source",
                                     "as_of_utc", "bookings", "storage_gib_booked")},
        "totals": statement["published_by_category_usd"], "rows": statement["provider_rows"],
        "hold_usd": str(held), "hold_since": (prev or {}).get("hold_since", statement["as_of_utc"]),
        "statement_sha256": fingerprint(statement),
    }


def settle(record, provider_file, ledger):
    record, ledger = record.resolve(strict=True), ledger.resolve(strict=True)
    export = read(provider_file)
    if export.get("source") == "offline-fixture":
        require("artifacts" not in ledger.parts and "artifacts" not in record.parts,
                "fixture accounting requires a ledger copy and a temporary record")
    with (ledger.parent / ".qualification-budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        statement = inspect_export(record, export)
        statement["provider_export_sha256"] = digest(provider_file)
        data = read(ledger)
        book_statement(data, statement, read(record / "funding-handoff.json")["initial_view_sha256"], digest(ledger))
        archive = record / "billing-observations"
        archive.mkdir(exist_ok=True)
        path = archive / (fingerprint(statement) + ".json")
        publish(path, statement, immutable=True)
        if not (record / "pilot-billing-latest.json").is_file() or read(record / "pilot-billing-latest.json") != statement:
            # A quote referencing an earlier amount must not remain the current step-5 decision.
            for name in ("step-5-projection.json", "verified-observations.json", "pilot-billing-settled.json"):
                archive_current(record, name)
        publish(ledger, data)
        publish(record / "pilot-billing-latest.json", statement)
        if statement["settled"]:
            publish(record / "pilot-billing-settled.json", statement)
        return statement


def verify_settlement(record, ledger):
    """Recompute resource totals from immutable scoped rows and check the live ledger read-only."""
    bill = read(record / "pilot-billing-latest.json")
    evidence = record / "billing-observations" / (fingerprint(bill) + ".json")
    require(read(evidence) == bill, "missing immutable settlement observation")
    data = read(ledger)
    state = data["fixed_200_accounting"]
    require(state["statement_sha256"] == fingerprint(bill) and data["experiment_id"] == EXPERIMENT
            and state["rows"] == bill["provider_rows"] and fingerprint(state["rows"]) == bill["provider_row_digest"]
            and state["capture_id"] == bill["capture_id"] and state["volume_id"] == bill["volume_id"],
            "settlement does not match the ledger")
    export = {k: bill[k] for k in ("run_id", "capture_id", "volume_id", "as_of_utc", "source",
                                   "period_start_utc", "period_end_utc")}
    fresh = inspect_export(record, {**export, "apps": list(bill["apps"].values()), "billing_rows": bill["provider_rows"]})
    require(all(bill[k] == v for k, v in fresh.items() if k not in {"pending", "settled"})
            and (not bill["settled"] or not fresh["pending"]), "provider, lease or transfer evidence changed")
    if bill["settled"]:
        require(read(record / "pilot-billing-settled.json") == bill and not bill["pending"], "not settled")
    rows = [r for r in data["completed_runs"] if r["run_id"] == RUN or r["run_id"].startswith(LATE_PREFIX)]
    require([r["run_id"] for r in rows] == bill["bookings"] == state["bookings"]
            and RUN not in data["reservations"]
            and decimal(data["reservations"].get(HOLD, {}).get("estimated_usd", 0)) == decimal(bill["unposted_allowance_usd"])
            and all(sum((decimal(r[k + "_usd"]) for r in rows), D(0)) == decimal(bill["published_by_category_usd"][k])
                    for k in CATEGORIES), "posted charges or unposted allowance do not match the ledger")
    return bill


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("provider_export", type=Path)
    parser.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()
    receipt = settle(args.record, args.provider_export, args.ledger)
    print(json.dumps({k: receipt[k] for k in ("settled", "pending", "published_by_category_usd",
                                               "published_total_usd", "unposted_allowance_usd")}, indent=2))
    raise SystemExit(0 if receipt["settled"] else 2)
