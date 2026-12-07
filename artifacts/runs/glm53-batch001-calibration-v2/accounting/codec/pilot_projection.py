"""Produce the step-5 decision from the joined pilot. The CLI always reopens the evidence."""

from decimal import Decimal as D, ROUND_CEILING
from pathlib import Path

from pilot_limits import EGRESS_RATE, RATE, VOLUME_RATE
from pilot_settlement import FROZEN, GIB, decimal, digest, read, require

TARGET, SHARD_TARGET, MAX_OUTPUT = 10_000_000, 1_000_000, 32_768
TARGET_MIX = {"code": 40, "math": 30, "stem": 20, "chat": 10}
RELEASE = "349584e4184a6ce7c1cb4e05dcdfb7263678466550ff9feb7bf0a6060f210c7d"


def ceil(value):
    return int(D(value).to_integral_value(rounding=ROUND_CEILING))


def frozen_reserve(batch, attempted, queues):
    """Authenticate the ten physical family tables, including the per-shard maximum family size."""
    import duckdb

    batch = Path(batch).resolve(strict=True)
    manifest = batch / "release.json"
    require(digest(manifest) == RELEASE, "wrong frozen reserve release")
    payloads = read(manifest)["payloads"]

    def included(name):
        p = batch / name
        require(not p.is_symlink() and p.resolve() == p and
                payloads[name] == {"bytes": p.stat().st_size, "sha256": digest(p)}, f"reserve table changed: {name}")
        return p

    receipt = read(included("queues/receipt.json"))
    require(receipt["retained_training_reply_target_per_100"] == TARGET_MIX and
            receipt["candidate_family_caps"]["train"] == 4800, "wrong frozen train mix or reserve cap")
    shards, seen = {}, set()
    with duckdb.connect(config={"threads": 1, "autoload_known_extensions": False,
                                "autoinstall_known_extensions": False}) as db:
        for i in range(10):
            s = f"shard-{i:02d}"
            name = f"queues/train/{s}/families.parquet"
            db.from_parquet(str(included(name))).create_view("families", replace=True)
            rows = db.execute("SELECT family_id,prefix_turns FROM families WHERE split='train' AND logical_shard=?"
                              " AND NOT dispatch_authorized ORDER BY queue_order", [i]).fetchall()
            members = dict(rows)
            require(len(rows) == len(members) == receipt["train_shards"][s]["candidate_families"] == 480
                    and not seen.intersection(members), "unexpected train family count or ownership")
            seen.update(members)
            pilot = set(attempted.get(s, []))
            if i < 2:
                p = queues / (s + ".json")
                require(digest(p) == FROZEN[str(i)], "changed projected pilot queue")
                staged = {t["family_id"] for t in read(p)["turns"]}
                require(len(staged) == 100 and pilot <= staged <= members.keys(), "pilot credit outside frozen shard")
            remaining = [n for fam, n in rows if fam not in pilot]
            shards[s] = {"families": len(rows), "already_attempted_families": len(pilot),
                         "remaining_frozen_families": len(remaining), "possible_turns": sum(members.values()),
                         "remaining_possible_turns": sum(remaining), "max_remaining_turns_per_family": max(remaining, default=0),
                         "family_table_sha256": payloads[name]["sha256"]}
    return {"release_sha256": RELEASE, "receipt_sha256": payloads["queues/receipt.json"]["sha256"], "shards": shards,
            "families": len(seen), "target_by_retained_reply_count_per_100": TARGET_MIX}


def forecast(o):
    """Calculate scenarios for a pilot already joined and checked by pilot_observations."""
    a, src, bill, store, reserve = (o["independent_native"], o["source_accounting"], o["finance"],
                                   o["storage"], o["reserve"])
    attempts = [len(v) for v in src["attempted_family_ids"].values()]
    require(o["status"] == "qualified" and not o["eligibility_failures"] and attempts == [100, 100]
            and a["retained_positions"] > 0 and o["recovery"] and bill["settled"], "no qualifying fixed-200 evidence")
    p = D(a["retained_positions"])
    mean = p / 200
    policies = reserve["shards"]
    nleft = sum(s["remaining_frozen_families"] for s in policies.values())
    require(nleft == 4600 and sum(a["positions_by_shard"].values()) == p, "wrong remaining physical reserve")
    compute = decimal(bill["published_compute_usd"])
    billed_seconds = decimal(bill["paid_equivalent_worker_seconds"])
    peak_bytes = D(store["sum_of_individual_volume_high_water_bytes_including_shared"])
    volume_b = D(store["all_downloaded_volume_bytes"])
    tensor_b = D(a["retained_tensor_bytes"])
    require(min(compute, billed_seconds, tensor_b, volume_b, peak_bytes) > 0, "missing positive unit-rate measurement")
    price_per_family, volume_per_family = compute / 200, volume_b / 200
    mean_shards = [D(v) / 100 for v in a["positions_by_shard"].values()]
    max_observed_family = max(a["per_family_positions"].values())
    shard_rows = {}
    for s, policy in policies.items():
        credit = a["positions_by_shard"].get(s, 0)
        missing = max(0, SHARD_TARGET - credit)
        available = policy["remaining_frozen_families"]
        needed = ceil(D(missing) / mean)
        left = min(available, needed)
        # The window reserves active families' MAX_OUTPUT before opening the crossing family.
        # Its own entire frozen prefix can still cross. This is a ceiling, not average yield.
        overshoot_bound = max(0, policy["max_remaining_turns_per_family"] * MAX_OUTPUT - 1) if missing else 0
        shard_rows[s] = {**policy, "pilot_positions_credited": credit, "remaining_to_individual_1m": missing,
                         "needed_families_at_pooled_mean_ceil": needed, "available_at_current_release": left,
                         "missing_families_at_pooled_mean": max(0, needed - available),
                         "expected_credit_plus_whole_family_positions": float(credit + left * mean),
                         "round_up_positions_at_mean_if_supply_existed": float(left * mean - missing) if left == needed else None,
                         "conditional_additional_position_ceiling_through_whole_family": missing + overshoot_bound,
                         "frozen_remaining_positions_ceiling_at_max_output": policy["remaining_possible_turns"] * MAX_OUTPUT}
    missing = sum(s["remaining_to_individual_1m"] for s in shard_rows.values())
    needed = sum(s["needed_families_at_pooled_mean_ceil"] for s in shard_rows.values())
    doable = sum(s["available_at_current_release"] for s in shard_rows.values())
    forecast_full = p + nleft * mean
    short = max(D(0), TARGET - forecast_full)
    projected_frozen_credit = sum(s["expected_credit_plus_whole_family_positions"] for s in shard_rows.values())
    source_gap = sum(s["missing_families_at_pooled_mean"] for s in shard_rows.values())
    mix = {}
    for d, target in TARGET_MIX.items():
        v = a["by_domain"][d]
        mix[d] = {**v, "frozen_candidate_turns": src["frozen_candidate_turns_by_domain"][d],
                  "target_reply_percent": target,
                  "target_replies_for_observed_total": float(D(a["retained_replies"]) * target / 100),
                  "actual_reply_percent": float(D(100) * v["retained_replies"] / a["retained_replies"]),
                  "actual_token_percent": float(D(100) * v["fresh_positions"] / p)}
    extra_peak = max(D(0), peak_bytes - volume_b)
    peak_per_family = peak_bytes / 200
    charge_per_hour = RATE * 10 * 3600
    safety = D("1.50")
    # Keep private spool off the retained Volume, but size its local disk for a full batch.
    spool_per_worker = max(max(v["sampled_peak_private_spool_bytes"] for v in store["shards"].values()),
                           o["recipe"]["max_concurrent_families"] * ((40_960 - 1) * (3 * 4096 * 2 + 8) + 4096))

    def scenario(n, positions, target_case):
        c = price_per_family * n
        volume_add, peak_add = volume_per_family * n, peak_per_family * n
        cap_compute = c * safety
        storage_bound = peak_add * safety / GIB * VOLUME_RATE
        transfer_bound = volume_add * safety / GIB * EGRESS_RATE * 5
        return {"future_whole_families": n, "additional_expected_positions": float(positions),
                "future_compute_at_measured_usd_per_family": str(c),
                "future_compute_at_measured_usd_per_position": str(positions * compute / p),
                "retained_tensor_gib_increment": float(positions * tensor_b / (p * GIB)),
                "downloadable_volume_gib_increment_including_journal": float(volume_add / GIB),
                "full_footprint_gib_including_retained_pilot": float((volume_b + volume_add) / GIB),
                "measured_peak_ratio_capacity_gib_increment": float(peak_add / GIB),
                "future_storage_30d_usd": str(volume_add * VOLUME_RATE / GIB),
                "future_one_pass_egress_usd": str(volume_add * EGRESS_RATE / GIB),
                "future_one_get_with_five_attempts_egress_usd": str(volume_add * EGRESS_RATE * 5 / GIB),
                "compute_circuit_breaker_usd": str(cap_compute), "retention_allowance_30d_usd": str(storage_bound),
                "egress_allowance_usd": str(transfer_bound),
                "incremental_spend_ceiling_usd_if_separately_approved": ceil(cap_compute + storage_bound + transfer_bound),
                "conditional_10m_scenario": target_case}

    frozen_case = scenario(doable, mean * doable, False)
    target_case = scenario(needed, mean * needed, True)
    timed = o["timing"]
    shard_workers = {}
    for name, positions in a["positions_by_shard"].items():
        ws = [w for w in timed["worker_timelines"].values() if w["shard"] == name]
        elapsed = sum((D(w["function_seconds"]) for w in ws), D(0))
        shard_workers[name] = {"positions": positions, "function_seconds_including_interrupt": str(elapsed),
                               "positions_per_function_second": float(D(positions) / elapsed),
                               "call_ids": [w["call_id"] for w in ws]}
    return {
        "schema": "fixed-200-step-5-v2", "source": bill["source"], "production_wave_dispatched": False,
        "ten_worker_authorized": False, "capture_id": o["evidence"]["capture_id"], "billing_sha256": o["billing_sha256"],
        "decision": ("OFFLINE FIXTURE: arithmetic exercise only; no production quote" if bill["source"] == "offline-fixture"
                     else "STOP: request separate approval" if not source_gap else
                     "STOP: current reserve falls short at observed yield; review new supply or a smaller objective"),
        "attempted_families": 200, "zero_yield_families": 200 - a["accepted_families"],
        "retained_replies": a["retained_replies"], "fresh_positions": int(p), "per_domain": mix,
        "source_order_sha256": o["evidence"]["source_order_sha256"], "source_states": src["source_states"],
        "all_reader_counts": src["counts"], "source_order_path": "reader-report/source-order.json",
        "mean_positions_per_attempted_family": float(mean),
        "on_pace_positions_after_200": float(D(TARGET) * 200 / 4800),
        "expected_positions_all_4800_before_stops": float(forecast_full), "target_positions": TARGET,
        "expected_shortfall_without_stops": float(short), "expected_after_per_shard_stops_and_family_rounding": projected_frozen_credit,
        "observed_shard_mean_sensitivity_full_reserve_positions": [float(p + nleft * min(mean_shards)),
                                                                    float(p + nleft * max(mean_shards))],
        "global_remaining_training_positions": max(0, TARGET - int(p)),
        "remaining_physical_positions_to_ten_individual_targets": missing,
        "estimated_unsupplied_families_after_per_shard_ceiling": source_gap, "shards": shard_rows,
        "largest_observed_family_positions": max_observed_family,
        "retained_tensor_bytes_per_position": float(tensor_b / p), "downloaded_bytes_per_position": float(volume_b / p),
        "observed_volume_high_water_bytes_above_get": int(extra_peak), "pilot_storage": store,
        "private_spool_design_bytes_per_worker": spool_per_worker,
        "measured_published_cost_categories_usd": bill["published_by_category_usd"],
        "measured_compute_usd_per_attempted_family": str(price_per_family),
        "published_compute_usd_per_million": str(compute * 1_000_000 / p),
        "published_all_resources_usd_per_million": str(decimal(bill["published_total_usd"]) * 1_000_000 / p),
        "pilot_unposted_allowance_usd_not_spend": bill["unposted_allowance_usd"],
        "pilot_month_storage_estimate_usd": bill["nominal_month_storage_usd"],
        "pilot_egress_bound_usd": bill["readback_and_peek_egress_ceiling_usd"],
        "pilot_throughput": {**timed, "per_logical_worker": shard_workers,
                             "positions_per_billed_4xh200_worker_second": float(p / billed_seconds),
                             "billed_H200_gpu_seconds": str(billed_seconds * 4)},
        "list_usd_per_hour_if_ten_busy": str(charge_per_hour),
        "frozen_reserve_only_scenario": frozen_case, "hypothetical_remaining_10m_at_pilot_yield": target_case,
        "recommended_additional_hard_cap_usd_now": 0, "conditional_review_cap_usd_for_frozen_work":
        frozen_case["incremental_spend_ceiling_usd_if_separately_approved"],
        "smaller_100_family_frozen_tranche_if_separately_approved": scenario(min(100, doable), min(100, doable) * mean, False),
        "options": ["Stop now; keep the verified pilot and its existing 30-day retention allowance.",
                    "Price a smaller fixed slice of the remaining frozen train families with the same per-family units.",
                    "Review a separately frozen train-only reserve extension before relying on missing families."
                    if source_gap else "Consider the measured 10M scenario only with a new approval and enforced limits."],
        "assumptions": [
            "Measured pilot includes startup, interruption, failed/held families and commit time. "
            "Both future unit-cost estimates use the pooled 200-family mean; eight shard yields are unmeasured.",
            "The two observed shard means are sensitivity cases, not confidence limits. "
            "Lengths, domain mix, holds, batch utilization, GPU pricing and concurrent Volume throughput may change.",
            "Each shard rounds families up separately and drains admitted families. Per-family maximum-output "
            "bounds assume the same verified family window and apply only to this frozen supply.",
            "Retention: 30 days, $0.09/GiB-month. Transfer: $0.04/GiB, one get with up to five billed attempts. "
            "Future estimates exclude a repeat transfer of the pilot, training, evaluation and retention beyond 30 days.",
            "The conditional incremental ceiling rounds up 1.50x measured compute plus 1.50x measured peak-based "
            "30-day storage and 1.50x whole-volume five-attempt transfer. This 50% cushion is policy, not a completion guarantee.",
            "Require independent dollar, per-shard byte and time limits, reserved budget, and a paid stop on exhaustion. "
            "The existing pilot reservation grants no headroom for the wave. True transient spool usage may exceed samples.",
        ],
    }


if __name__ == "__main__":
    from pilot_observations import main
    raise SystemExit(main())
