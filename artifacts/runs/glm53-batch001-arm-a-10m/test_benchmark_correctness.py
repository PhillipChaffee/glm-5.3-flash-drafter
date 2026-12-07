"""Offline controls. Run with PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3.12 <this file> -v."""

import copy
import inspect
import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

# The pinned comparator registers remote functions at import if Modal is installed.
sys.modules["modal"] = None
import benchmark_arm as bench
import score_benchmarks as score
from glm_flash_drafter.serving_eval import build_gate4a_qualification_matrix
from gpu.modal_workers import stage4_vllm as stage4

CASES = build_gate4a_qualification_matrix()
CONTROL = json.loads((score.RUN/"benchmark-interpretation-control.json").read_bytes())
STOP_CASE = next(c for c in CASES if c.case_id == CONTROL["case"])
FIXED = bench.pinned_inputs(score.RUN/"bench-inputs")
VLLM = NS(SamplingParams=NS)


def counts(proposed, accepted, cycles):
    return {bench.PROPOSED: proposed, bench.ACCEPTED: accepted, bench.CYCLES: cycles}


class FixtureEngine:
    """Minimal v0.34 response, metric snapshots and scheduler callbacks. No model or wall-clock data."""

    def __init__(self, name, *, steps=(), stop=None, trace=True, emit_steps=True, omit=(), trailing=False):
        self.name = name
        self.steps = steps
        self.stop = stop
        self.emit_steps = emit_steps
        self.omit = omit
        self.trailing = trailing
        self.totals = counts(0, 0, 0) if name != "target_only" else {}
        self.loggers = []
        self.llm_engine = NS(logger_manager=NS(stat_loggers=self.loggers) if trace else None, has_unfinished_requests=lambda: False)

    def get_metrics(self):
        return [NS(name=k, value=v, labels={"engine": "0", "model_name": str(bench.op.MODEL)})
                for k, v in self.totals.items() if k not in self.omit]

    def generate(self, prompts, sampling_params, use_tqdm):
        if use_tqdm:
            raise AssertionError("Unexpected progress display")
        events = [NS(num_drafts=1, num_draft_tokens=p, num_accepted_tokens=a) for p, a in self.steps]
        for event in events or [None]:
            if event:
                self.totals[bench.PROPOSED] += event.num_draft_tokens
                self.totals[bench.ACCEPTED] += event.num_accepted_tokens
                self.totals[bench.CYCLES] += 1
            if self.emit_steps:
                for observer in self.loggers:
                    observer.record(NS(spec_decoding_stats=event), None)
                    observer.log()
        output = [53]*sampling_params.max_tokens if self.stop is None else [53, self.stop]
        if self.trailing:
            output.append(54)
        sample = NS(token_ids=output, stop_reason=self.stop, finish_reason="length" if self.stop is None else "stop")
        return [NS(prompt_token_ids=q["prompt_token_ids"], finished=True, outputs=[sample]) for q in prompts]

def observed_case(case, *, steps=(), target_stop=None, arm_stop=None, trace=True, trailing=False, emit_steps=True):
    target = FixtureEngine("target_only", stop=target_stop)
    arm = FixtureEngine("A", steps=steps, stop=arm_stop, trace=trace, trailing=trailing, emit_steps=emit_steps)
    ref, _ = bench.run_qualification_case(stage4, VLLM, target, case, False)
    out, measured = bench.run_qualification_case(stage4, VLLM, arm, case, True)
    assert not arm.loggers, "The depth observer leaked into another request"
    return {"requested": asdict(case), "target_only": ref, "A": out, "single_request_verify_steps": measured,
            "observed": bench.qualification_verdict(case, ref, out, measured)}


def timing_fixture():
    records = []
    domains = {}
    for rnd, order in enumerate(FIXED["rounds"], 1):
        for name in order:
            width = bench.DRAFT_WIDTH[name]
            delta = counts(width, 0, 1) if width else {}
            pair = {"counters": delta, "counters_before": counts(0, 0, 0) if width else {}, "counters_after": delta.copy()}
            for bucket in bench.BUCKETS:
                for conc in FIXED["concurrencies"]:
                    # Sentinels exercise receipt shape; they are never published or interpreted as a measurement.
                    records.append({"round": rnd, "engine": name, "bucket": bucket, "concurrency": conc, "requests": 32,
                                    "generated_tokens": 32, "elapsed_seconds": 1, "output_tokens_per_second": 32,
                                    "output_digests": [bench.token_digest((i,)) for i in range(32)], "token_counts": [1]*32,
                                    "finish_reasons": ["stop"]*32, "stop_reasons": [None]*32, **copy.deepcopy(pair)})
            if rnd == 2 and width:
                domains[name] = {d: {"requests": n, "generated_tokens": n, **copy.deepcopy(pair)}
                                 for d, n in FIXED["validation_domain_counts"].items()}
    return {"rows": records, "validation_domain_counters": domains, "qualification_cases": [observed_case(c, trace=False) for c in CASES]}


class BenchmarkCorrectness(unittest.TestCase):
    def test_historical_payloads_and_validation_families_match_the_frozen_plan(self):
        history = score.RUN.parents[2]/"artifacts/datasets/open-perfectblend/af60f3c-family-audit-v1/evidence/history"
        for name in score.COHORTS["historical_96"]:
            self.assertEqual(bench.op.sha(history/(name+".jsonl")), FIXED["buckets"][name])
        train = bench.op.read(score.RUN/"inputs/native-capture.json")
        validation = set(FIXED["validation_family_by_slot"])
        self.assertEqual(len(validation), 32)
        self.assertFalse(validation.intersection(row["family"] for row in train["records"]))
        self.assertEqual(FIXED["rounds"], [["target_only", "native_mtp", "A"], ["A", "native_mtp", "target_only"]])
        self.assertEqual((FIXED["historical_slots"], FIXED["test_requests"]), (96, 0))

    def test_known_export_receipt_and_all_three_mounted_files_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            milestone, export = root/"sealed", root/"export"
            milestone.mkdir()
            export.mkdir()
            (milestone/".sealed-endpoint").touch()
            files = {"checkpoint_sha256": milestone/"checkpoint.pt", "model_sha256": export/"model.safetensors",
                     "export_config_sha256": export/"config.json"}
            for field, path in files.items():
                path.write_bytes(field.encode())
            binding = {field: bench.op.sha(p) for field, p in files.items()}
            remote, local = root/"remote.json", root/"returned.json"
            bench.op.save(remote, binding)
            score.publish(local, binding)
            expected = bench.op.sha(local)
            with patch.object(bench, "MILESTONE", milestone), patch.object(bench, "EXPORT", export):
                bench.verify_mounted_checkpoint(bench.read_pinned_json(remote, expected, "Foreign receipt"))
                for field, path in files.items():
                    with self.subTest(mounted_file=path.name):
                        path.write_bytes(b"different")
                        with self.assertRaisesRegex(ValueError, "Different checkpoint"):
                            bench.verify_mounted_checkpoint(binding)
                        path.write_bytes(field.encode())
                (milestone/".sealed-endpoint").unlink()
                with self.assertRaisesRegex(ValueError, "Different checkpoint"):
                    bench.verify_mounted_checkpoint(binding)
            bench.op.save(remote, {**binding, "checkpoint_sha256": "0"*64})
            with self.assertRaisesRegex(ValueError, "Foreign receipt"):
                bench.read_pinned_json(remote, expected, "Foreign receipt")

    def test_unreached_stop_reproduces_original_false_pass_without_counting_evidence(self):
        sample = ((53,)*18, "length", None)
        legacy = stage4._evaluate_rollback_case(STOP_CASE, sample, sample)
        self.assertIs(legacy["passed"], CONTROL["comparator_reported_pass"])
        record = observed_case(STOP_CASE, trace=False)
        actual = record["observed"]
        self.assertIs(actual["output_behavior_ok"], True)
        self.assertIs(actual["greedy_tokens_equal"], True)
        self.assertIs(actual["target_requested_stop_reached"], False)
        self.assertIs(actual["arm_a_requested_stop_reached"], False)
        self.assertEqual(actual["requested_depth_status"], "not_instrumented")
        self.assertIsNone(actual["observed_rollback_depth"])

    def test_count_only_a_corroborated_full_width_depth_on_this_request(self):
        width, a = STOP_CASE.verify_rows - 1, STOP_CASE.accepted_draft_tokens
        for steps, trace, emit, status in (([(width, a)], True, True, "observed"), ([], True, True, "unexercised"),
                                          ([(width-1, a)], True, True, "unexercised"),
                                          ([(width, a)], True, False, "not_instrumented")):
            with self.subTest(status=status, steps=steps):
                result = observed_case(STOP_CASE, steps=steps, trace=trace, emit_steps=emit)["observed"]
                self.assertEqual(result["requested_depth_status"], status)
                self.assertEqual(result["observed_rollback_depth"], width-a if status == "observed" else None)
                self.assertIs(result["arm_a_requested_stop_reached"], False)
        full = next(c for c in CASES if c.case_id == "sweep_a8_mod0_greedy")
        self.assertEqual(observed_case(full, steps=[(8, 8)])["observed"]["observed_rollback_depth"], 0)

    def test_stop_hit_trailing_tokens_and_sampled_outputs(self):
        stop = STOP_CASE.stop_token_id
        good = observed_case(STOP_CASE, arm_stop=stop, target_stop=stop)["observed"]
        self.assertTrue(good["output_behavior_ok"] and good["arm_a_requested_stop_reached"])
        self.assertEqual(good["requested_depth_status"], "unexercised")
        trailing = observed_case(STOP_CASE, arm_stop=stop, target_stop=stop, trailing=True)["observed"]
        self.assertFalse(trailing["output_behavior_ok"])
        self.assertFalse(trailing["arm_a_requested_stop_reached"])
        sampled = next(c for c in CASES if c.temperature > 0 and c.stop_token_id is not None)
        verdict = observed_case(sampled, target_stop=sampled.stop_token_id)["observed"]
        self.assertTrue(verdict["output_behavior_ok"] and verdict["target_requested_stop_reached"])
        self.assertIsNone(verdict["greedy_tokens_equal"])
        self.assertFalse(verdict["arm_a_requested_stop_reached"])

    def test_worker_rejects_each_missing_scalar_in_both_speculative_engines(self):
        for name in ("A", "native_mtp"):
            for metric in bench.METRICS:
                with self.subTest(engine=name, missing=metric), self.assertRaisesRegex(ValueError, "missing.*counters"):
                    bench.measure_requests(VLLM, stage4, FixtureEngine(name, steps=[(1, 0)], omit=[metric]), name, [[1]], 1, FIXED)

    def test_a_missing_depth_snapshot_or_a_misordered_output_have_different_outcomes(self):
        engine = FixtureEngine("A", steps=[(8, 1)], omit=[bench.ACCEPTED])
        observed, steps = bench.run_qualification_case(stage4, VLLM, engine, STOP_CASE, True)
        self.assertIsNone(steps)
        self.assertEqual(observed["token_count"], 18)
        target = FixtureEngine("target_only")
        generate = target.generate
        with patch.object(target, "generate", side_effect=lambda **kwargs: list(reversed(generate(**kwargs)))):
            with self.assertRaisesRegex(ValueError, "misordered"):
                bench.measure_requests(VLLM, stage4, target, "target_only", [[1], [2]], 2, FIXED)

    def test_measured_zero_acceptance_is_valid_but_reset_and_impossible_deltas_are_not(self):
        for name in ("A", "native_mtp"):
            width = bench.DRAFT_WIDTH[name]
            with patch.object(bench.time, "monotonic", side_effect=(1, 2)):
                row = bench.measure_requests(VLLM, stage4, FixtureEngine(name, steps=[(width, 0)]), name, [[1]], 1, FIXED)
            self.assertEqual(score.checked_counters(name, row), counts(width, 0, 1))
            for start, end in ((counts(1, 1, 1), counts(2, 0, 2)), (counts(1, 1, 1), counts(1, 1, 1)),
                               (counts(0, 0, 0), counts(width+1, 0, 1)), (counts(0, 0, 0), counts(1, 2, 1))):
                with self.subTest(name=name, end=end), self.assertRaises(ValueError):
                    bench.counter_delta(name, start, end)
        with self.assertRaises(ValueError):
            bench.counter_delta("target_only", counts(0, 0, 0), counts(1, 0, 1))

    def test_uninstrumented_depth_preserves_every_timing_cell_but_no_rollback_successes(self):
        result = timing_fixture()
        q, rows, domains = score.checked_measurements(result, FIXED)
        self.assertEqual((len(rows), len(domains), q["output_behavior_passed"]), (96, 8, 25))
        self.assertEqual(q["requested_depth"], {"not_instrumented": 25, "unexercised": 0, "observed": 0})
        self.assertEqual((q["requested_stop_cases"], q["both_reached_requested_stop"], q["neither_reached_requested_stop"]), (12, 0, 12))
        self.assertNotIn("rollback_cases_passed", q)
        result["qualification_cases"][0]["observed"]["requested_depth_status"] = "observed"
        with self.assertRaisesRegex(ValueError, "verdict differs"):
            score.checked_measurements(result, FIXED)

    def test_scorer_rejects_missing_counters_per_cell_and_domain_before_pooling(self):
        result = timing_fixture()
        for name in ("A", "native_mtp"):
            for field in ("counters_before", "counters_after", "counters"):
                r = next(r for r in result["rows"] if r["engine"] == name)
                with self.subTest(engine=name, field=field), patch.dict(r, {field: counts(0, 0, 0)}):
                    del r[field][bench.ACCEPTED]
                    with self.assertRaisesRegex(ValueError, "missing.*counters"):
                        score.checked_timing_rows(result, FIXED)
            d = result["validation_domain_counters"][name]["code"]
            with patch.dict(d, {"counters": {}}), self.assertRaisesRegex(ValueError, "missing.*counters"):
                score.domain_acceptance(result["validation_domain_counters"], FIXED)
        del result["validation_domain_counters"]["A"]["stem"]
        with self.assertRaisesRegex(ValueError, "Missing.*domain"):
            score.domain_acceptance(result["validation_domain_counters"], FIXED)

    def test_greedy_comparison_preserves_mismatched_slots_round_and_engine(self):
        rows = score.checked_timing_rows(timing_fixture(), FIXED)
        rows[1, "A", "code", 4]["output_digests"][7] = bench.token_digest((975,))
        rows[1, "native_mtp", "code", 4]["stop_reasons"][3] = STOP_CASE.stop_token_id
        rows[2, "target_only", "code", 4]["output_digests"][2] = bench.token_digest((412,))
        comparisons = score.exact_agreement(rows, FIXED)
        def cell(name, ref, rnd):
            return comparisons["historical_96/target_only/" + name]["cells"][f"target_r{ref}/r{rnd}/code/c4"]
        self.assertEqual(cell("A", 1, 1)["token_mismatch_slots"], [7])
        self.assertEqual(cell("A", 2, 2)["token_mismatch_slots"], [2])
        self.assertEqual(cell("target_only", 1, 2)["token_mismatch_slots"], [2])
        self.assertEqual(cell("native_mtp", 1, 1)["termination_mismatch_slots"], [3])
        self.assertFalse(comparisons["historical_96/target_only/A"]["all_slots_match"])

    def test_pinned_inputs_and_schedule_reject_one_changed_byte_or_pass_order(self):
        source = score.RUN/"bench-inputs"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path in source.iterdir():
                shutil.copyfile(path, root/path.name)
            bench.pinned_inputs(root)
            for name in ("benchmarks.json", "batch001_validation.jsonl"):
                with (root/name).open("ab") as f:
                    f.write(b"\n")
                with self.assertRaisesRegex(ValueError, "Changed benchmark"):
                    bench.pinned_inputs(root)
                shutil.copyfile(source/name, root/name)
        wrong_passes = [{"round": r, "engine": n} for r in (1,2) for n in FIXED["rounds"][0]]
        with self.assertRaisesRegex(ValueError, "pass order"):
            score.verify_passes({"passes": wrong_passes}, FIXED)

    def test_export_abi_target_ticket_and_training_checkpoint_binding(self):
        self.assertEqual(tuple(inspect.signature(bench.export).parameters), ("ticket", "volume", "call"))
        self.assertIsNone(sys.modules["modal"])
        evidence = score.RUN.parent/"glm53-arm-a-native-trainer-qualification/evidence/target-weight-metadata.json"
        self.assertEqual(bench.op.sha(evidence), bench.TARGET["target_weight_metadata_sha256"])
        root = score.RUN.parents[2]/"reference/glm-5.3-flash"
        self.assertEqual(bench.op.sha(root/"config.json"), bench.TARGET["config_sha256"])
        self.assertEqual(bench.op.sha(root/"model.safetensors.index.json"), bench.TARGET["weight_index_sha256"])
        ticket = {"stage": "benchmark", "manifest_sha256": bench.op.MANIFEST, "benchmarks_sha256": bench.BENCHMARKS_SHA256,
                  "benchmark_driver_sha256": bench.op.sha(Path(bench.__file__)), "image": bench.SERVING_IMAGE,
                  "target_weight_metadata_sha256": bench.TARGET["target_weight_metadata_sha256"]}
        bench.check_ticket(ticket, "benchmark")
        for field in ("image", "benchmarks_sha256", "target_weight_metadata_sha256", "benchmark_driver_sha256"):
            with patch.dict(ticket, {field: "different"}), self.assertRaises(ValueError):
                bench.check_ticket(ticket, "benchmark")
        trained = {"status": "stopped_at_ceiling", "arm_name": "A", "manifest_sha256": bench.op.MANIFEST, "resume_verified": True,
                   "step": 78216, "tokens_seen": 10000000, "next_cursor": {"sample_index": 3372, "block_index": 88, "block_offset": 7},
                   "milestone_dir": str(bench.MILESTONE), "training_stream_sha256": bench.json_sha([bench.op.MANIFEST, "train"]),
                   "call_id": "training-fixture", "checkpoint_sha256": "1"*64}
        export = {"status": "verified_export", "milestone": 10000000, "step": trained["step"], "verified_tensors": 62,
                  "model_path": str(bench.EXPORT), "manifest_sha256": bench.op.MANIFEST, "training_call_id": trained["call_id"],
                  "training_stream_sha256": trained["training_stream_sha256"], "call_id": "export-fixture",
                  "checkpoint_sha256": "1"*64, "model_sha256": "2"*64, "export_config_sha256": "3"*64}
        self.assertEqual(bench.checkpoint_binding(trained, export)["export_call_id"], export["call_id"])
        for field, value in (("training_call_id", "another call"), ("checkpoint_sha256", "4"*64), ("milestone", 50000)):
            with patch.dict(export, {field: value}), self.assertRaisesRegex(ValueError, "Different checkpoint"):
                bench.checkpoint_binding(trained, export)


def save_evidence(tests_run):
    failures = {}
    for name in ("A", "native_mtp"):
        failures[name] = {}
        for metric in sorted(bench.METRICS):
            try:
                bench.measure_requests(VLLM, stage4, FixtureEngine(name, omit=[metric]), name, [[1]], 1, FIXED)
            except ValueError as error:
                failures[name][metric] = str(error)
            else:
                raise AssertionError(f"{name} admitted a missing {metric}")
    sample = ((53,)*18, "length", None)
    legacy = stage4._evaluate_rollback_case(STOP_CASE, sample, sample)
    q, rows, domains = score.checked_measurements(timing_fixture(), FIXED)
    sources = ("benchmark_arm.py", "score_benchmarks.py", "test_benchmark_correctness.py", "benchmark-interpretation-control.json")
    report = {"status": "passed", "basis": "CPU-only fixture controls and local file readback; no model, GPU or provider call",
              "training_or_benchmark_result": False, "test_count": tests_run,
              "rerun_from_repository_root": "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3.12 artifacts/runs/glm53-batch001-arm-a-10m/test_benchmark_correctness.py -v",
              "source_sha256": {name: bench.op.sha(score.RUN/name) for name in sources},
              "benchmarks_sha256": bench.BENCHMARKS_SHA256, "bucket_sha256": FIXED["buckets"],
              "validation_family_training_overlap": 0, "target_weight_metadata_sha256": bench.TARGET["target_weight_metadata_sha256"],
              "missing_counter_rejections": failures,
              "unreached_stop_control": {"case_id": STOP_CASE.case_id, "requested_stop_id": STOP_CASE.stop_token_id,
                                        "pinned_comparator_passed": legacy["passed"], **q["by_case"][STOP_CASE.case_id]},
              "uninstrumented_matrix_control": {"timing_cells_admitted": len(rows), "domain_records_admitted": len(domains),
                                              "qualification_outputs_checked": q["cases_compared"], "depth": q["requested_depth"],
                                              "stops_requested": q["requested_stop_cases"], "stops_reached_on_both": q["both_reached_requested_stop"]}}
    path = score.RUN/"benchmark-correctness-local.json"
    score.publish(path, report)
    print(path)


if __name__ == "__main__":
    write = "--write-evidence" in sys.argv
    if write:
        sys.argv.remove("--write-evidence")
    result = unittest.main(exit=False).result
    if not result.wasSuccessful():
        raise SystemExit(1)
    if write:
        save_evidence(result.testsRun)
