"""Score the two fixed rounds against their own target-only outputs and sealed Arm A export."""

import math
from collections import Counter
from dataclasses import asdict
from itertools import product

import benchmark_arm as bench
from glm_flash_drafter.serving_eval import build_gate4a_qualification_matrix
from gpu.modal_workers.weighted_vllm_patch import PATCHED_SHA256, VENDOR_SHA256
from prepare_input import RUN, digest, load, publish, verify

COHORTS = {"batch001_validation": ("batch001_validation",), "historical_96": ("code", "chat", "long_context_4k_48k")}


def checked_counters(name, row):
    delta = bench.counter_delta(name, row["counters_before"], row["counters_after"])
    bench.check_counter_snapshot(name, row["counters"])
    verify(delta == row["counters"], f"{name}: reported counters differ from measured interval")
    return delta


def checked_timing_rows(result, fixed):
    engines, concs = fixed["rounds"][0], fixed["concurrencies"]
    rows = {(r["round"], r["engine"], r["bucket"], r["concurrency"]): r for r in result["rows"]}
    expected = set(product((1, 2), engines, bench.BUCKETS, concs))
    verify(rows.keys() == expected and len(rows) == len(result["rows"]), "Missing or repeated timing cells")
    for (_, name, _, _), row in rows.items():
        n, seconds = row["generated_tokens"], row["elapsed_seconds"]
        verify(type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0 and type(n) is int
               and all(len(row[k]) == row["requests"] == fixed["slots_per_bucket"] for k in
                       ("output_digests", "token_counts", "finish_reasons", "stop_reasons")), "Invalid timing or slot count")
        for sha, length, finish, stop in zip(row["output_digests"], row["token_counts"], row["finish_reasons"], row["stop_reasons"], strict=True):
            verify(bench.is_sha(sha) and type(length) is int and 0 < length <= fixed["max_new_tokens"]
                   and (finish == "stop" or (finish == "length" and length == fixed["max_new_tokens"]))
                   and (stop is None or (type(stop) is int and finish == "stop")), "Invalid per-slot output")
        verify(sum(row["token_counts"]) == n and math.isclose(row["output_tokens_per_second"], n / seconds),
               "Reported rate or generated count differs from measured values")
        checked_counters(name, row)
    return rows


def qualification_summary(records):
    cases = build_gate4a_qualification_matrix()
    verify(len(records) == len(cases) == 25, "Incomplete qualification matrix")
    by_case = {}
    for case, record in zip(cases, records, strict=True):
        verify(record["requested"] == asdict(case), "Different qualification case or order")
        verdict = bench.qualification_verdict(case, record["target_only"], record["A"], record["single_request_verify_steps"])
        verify(verdict == record["observed"], "Qualification verdict differs from the observed evidence: " + case.case_id)
        by_case[case.case_id] = verdict
    outcomes = list(by_case.values())
    stops = [v for v in outcomes if v["arm_a_requested_stop_reached"] is not None]
    depth = Counter(v["requested_depth_status"] for v in outcomes)
    return {"cases_compared": len(cases), "output_behavior_passed": sum(v["output_behavior_ok"] for v in outcomes),
            "greedy_comparisons": sum(v["greedy_tokens_equal"] is not None for v in outcomes),
            "greedy_token_matches": sum(v["greedy_tokens_equal"] is True for v in outcomes),
            "sampled_output_checks": sum(v["greedy_tokens_equal"] is None for v in outcomes),
            "requested_stop_cases": len(stops), "target_only_reached_requested_stop": sum(v["target_requested_stop_reached"] for v in stops),
            "arm_a_reached_requested_stop": sum(v["arm_a_requested_stop_reached"] for v in stops),
            "both_reached_requested_stop": sum(v["target_requested_stop_reached"] and v["arm_a_requested_stop_reached"] for v in stops),
            "neither_reached_requested_stop": sum(not v["target_requested_stop_reached"] and not v["arm_a_requested_stop_reached"] for v in stops),
            "requested_depth": {k: depth[k] for k in ("observed", "unexercised", "not_instrumented")},
            "depth_evidence": "A single-request scheduler step with the full proposed width and requested accepted prefix. "
                              "Depth is the rejected suffix length; zero means full acceptance. "
                              "A natural depth does not establish a forced pool slot, a stop on that step, or internal state restoration.",
            "by_case": by_case}


def compare_slots(target, other):
    token_misses, finish_misses = [], []
    for i, (ref, candidate) in enumerate(zip(target["output_digests"], other["output_digests"], strict=True)):
        if ref != candidate or target["token_counts"][i] != other["token_counts"][i]:
            token_misses.append(i)
        if (target["finish_reasons"][i], target["stop_reasons"][i]) != (other["finish_reasons"][i], other["stop_reasons"][i]):
            finish_misses.append(i)
    count = len(target["output_digests"])
    return {"comparisons": count, "identical_token_sequences": count - len(token_misses),
            "identical_completions": count - len(set(token_misses) | set(finish_misses)),
            "token_mismatch_slots": token_misses, "termination_mismatch_slots": finish_misses}


def exact_agreement(rows, fixed):
    agreement = {}
    for cohort, subset in COHORTS.items():
        for name in fixed["rounds"][0]:
            cells = {}
            pairs = ((1, 2),) if name == "target_only" else ((1, 1), (2, 2))
            for (ref, rnd), bucket, conc in product(pairs, subset, fixed["concurrencies"]):
                cells[f"target_r{ref}/r{rnd}/{bucket}/c{conc}"] = compare_slots(
                    rows[ref, "target_only", bucket, conc], rows[rnd, name, bucket, conc])
            totals = {key: sum(cell[key] for cell in cells.values())
                      for key in ("comparisons", "identical_token_sequences", "identical_completions")}
            agreement[f"{cohort}/target_only/{name}"] = {
                **totals, "all_slots_match": totals["identical_completions"] == totals["comparisons"], "cells": cells}
    return agreement


def acceptance_metrics(name, counts):
    if name == "target_only":
        return {"accepted": None, "proposed": None, "draft_cycles": None, "accepted_fraction": None, "accepted_per_cycle": None}
    p, a, n = (counts[k] for k in (bench.PROPOSED, bench.ACCEPTED, bench.CYCLES))
    return {"accepted": a, "proposed": p, "draft_cycles": n, "accepted_fraction": a/p, "accepted_per_cycle": a/n}


def pooled(name, rows):
    counts = Counter()
    for row in rows:
        counts.update(row["counters"])
    seconds = sum(row["elapsed_seconds"] for row in rows)
    n = sum(row["generated_tokens"] for row in rows)
    return {"tokens_per_second": n/seconds, "timed_seconds": seconds, "tokens": n, "requests": sum(r["requests"] for r in rows),
            **acceptance_metrics(name, counts)}


def domain_acceptance(records, fixed):
    domains = {}
    verify(set(records) == {"A", "native_mtp"}, "Missing speculative engine in domain probes")
    for name, by_domain in records.items():
        verify(by_domain.keys() == fixed["validation_domain_counts"].keys(), "Missing or unexpected validation domain")
        for domain, row in by_domain.items():
            count = row["requests"]
            verify(count == fixed["validation_domain_counts"][domain] and type(row["generated_tokens"]) is int
                   and count <= row["generated_tokens"] <= count * fixed["max_new_tokens"], "Different domain probe counts")
            domains[f"{name}/{domain}"] = {"requests": count, **acceptance_metrics(name, checked_counters(name, row))}
    return domains


def verify_passes(result, fixed):
    passes = result["passes"]
    expected = [(rnd, name) for rnd, order in enumerate(fixed["rounds"], 1) for name in order]
    verify([(p["round"], p["engine"]) for p in passes] == expected, "Different counterbalanced pass order")
    for p in passes:
        bench.check_settings(p["engine"], p["settings"], passes[0]["settings"]["common"])
        if p["engine"] == "A":
            workers = p["capture_workers"]
            verify(sorted(w["rank"] for w in workers) == list(range(4))
                   and all(w["boundaries"] == [43, 44, 45] and w["weighted_decoders"] == []
                           and w["patched_sha256"] == PATCHED_SHA256 for w in workers), "Unverified Arm A capture workers")
        else:
            verify(p["capture_workers"] is None, "Unexpected baseline capture hook")


def checked_measurements(result, fixed):
    qualification = qualification_summary(result["qualification_cases"])
    verify(qualification["output_behavior_passed"] == qualification["cases_compared"], "Qualification output behavior failed")
    return qualification, checked_timing_rows(result, fixed), domain_acceptance(result["validation_domain_counters"], fixed)


def summarize():
    attempts = {s: RUN/"control"/(s+"-01") for s in ("train", "export", "benchmark")}
    trained, exported, result = (load(path/"returned.json") for path in attempts.values())
    for path, receipt in zip(attempts.values(), (trained, exported, result), strict=True):
        verify(load(path/"call.json")["call_id"] == receipt["call_id"], "Different returned call: " + path.name)
    ticket = load(attempts["benchmark"]/"intent.json")
    bench.check_ticket(ticket, "benchmark")
    fixed = bench.pinned_inputs(RUN/"bench-inputs")
    binding = bench.checkpoint_binding(trained, exported)
    export_ticket = load(attempts["export"]/"intent.json")
    verify(export_ticket["benchmark_driver_sha256"] == exported["benchmark_driver_sha256"]
           and ticket["export_result_sha256"] == digest(attempts["export"]/"returned.json")
           and ticket["out_id"] == export_ticket["out_id"] == load(attempts["train"]/"intent.json")["out_id"],
           "Different export ticket or checkpoint volume")
    binding.update(target=bench.TARGET, benchmarks_sha256=bench.BENCHMARKS_SHA256, prompt_hashes=fixed["buckets"],
                   benchmark_driver_sha256=ticket["benchmark_driver_sha256"], export_result_sha256=ticket["export_result_sha256"],
                   image=ticket["image"], commit=ticket["commit"])
    verify(all(result[k] == v for k, v in binding.items()) and result["status"] == "complete" and result["test_requests"] == 0
           and result["vllm"] == "0.34.0" and result["patch"]["patched_sha256"] == PATCHED_SHA256
           and result["patch"]["vendor_sha256"] == VENDOR_SHA256 and len(result["gpus"]) == 4
           and len({g.split(",")[1].strip() for g in result["gpus"]}) == 4 and all("H200" in g for g in result["gpus"]),
           "Benchmark has different target, checkpoint, serving config, inputs or hardware")
    verify_passes(result, fixed)
    qualification, rows, domains = checked_measurements(result, fixed)
    agreement = exact_agreement(rows, fixed)
    engines = fixed["rounds"][0]
    tables = {}
    for cohort, buckets in COHORTS.items():
        groups = {name: [r for (_, eng, b, _), r in rows.items() if eng == name and b in buckets] for name in engines}
        stats = {name: pooled(name, group) for name, group in groups.items()}
        for name, entry in stats.items():
            matches = agreement[f"{cohort}/target_only/{name}"]
            entry["exact_output_check"] = {k: matches[k] for k in ("comparisons", "identical_completions", "all_slots_match")}
            entry["exact_output_check"]["reference"] = "target_only_other_round" if name == "target_only" else "target_only_same_round"
            entry["ratio_to_target_only"] = entry["tokens_per_second"]/stats["target_only"]["tokens_per_second"]
            entry["ratio_to_native_mtp"] = entry["tokens_per_second"]/stats["native_mtp"]["tokens_per_second"]
            entry["round_tokens_per_second"] = [pooled(name, [r for r in groups[name] if r["round"] == i])["tokens_per_second"] for i in (1, 2)]
        tables[cohort] = stats
    report = {**binding, "benchmark_call_id": result["call_id"], "benchmark_result_sha256": digest(attempts["benchmark"]/"returned.json"),
              "matched_rounds": 2, "round_order": fixed["rounds"], "slots_per_bucket": fixed["slots_per_bucket"],
              "historical_slots": fixed["historical_slots"], "validation_slots": len(fixed["validation_family_by_slot"]),
              "qualification": qualification, "timing_groups": tables, "validation_acceptance_by_domain": domains,
              "by_bucket_concurrency": {f"{e}/{b}/{c}": pooled(e, [rows[i,e,b,c] for i in (1,2)])
                                        for e,b,c in product(engines, bench.BUCKETS, fixed["concurrencies"])},
              "timing_basis": "Each engine's actual generated tokens divided by generation wall time, including prefill. "
                              "Warmup, engine loads and qualification/domain probes are untimed. "
                              "Compare exact_greedy_agreement before interpreting throughput as equivalent output.",
              "exact_greedy_agreement": agreement, "slot_index_base": 0, "sealed_test_requests": 0}
    publish(RUN/"benchmark-summary.json", report)
    return report


if __name__ == "__main__":
    import json
    print(json.dumps(summarize()["timing_groups"], indent=2))
