"""CPU behavior tests for the V10.5 benchmark; no torch or real nvidia-smi."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "code_to_review_and_optimize/scripts/bench_v10_all.py"
SPEC = importlib.util.spec_from_file_location("bench_v105_under_test", SCRIPT)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


def response(meta=None):
    return {"text": "answer", "meta_info": {"completion_tokens": 10, **(meta or {})}}


def generate(meta=None, wall=20.0, contract=None, field="first_token_latency"):
    raw = response(meta)
    return bench.gen_one({"text": "question"}, post_fn=lambda *args, **kwargs: (raw, wall),
                         timing_contract=contract, server_ttft_field=field)


def no_mtp_info(**extra):
    return {"server_args": {"speculative_algorithm": None, "model_path": "/model",
                            "kv_cache_dtype": "fp8_e5m2"}, "pid": 100, **extra}


class TimingTests(unittest.TestCase):
    def test_prefill_latency_is_not_ttft(self):
        result = generate({"e2e_latency": 10.0, "prefill_latency": 2.0},
                          contract=bench.SERVER_TIMING_CONTRACT)
        self.assertIsNone(result["ttft"])
        self.assertIsNone(result["tps_decode"])
        self.assertEqual(result["decode_unavailable_reason"], "missing_or_invalid_service_first_token_latency")
        self.assertEqual(result["raw_response"]["meta_info"]["prefill_latency"], 2.0)

    def test_missing_contract_does_not_infer_timer_origin(self):
        result = generate({"e2e_latency": 10.0, "first_token_latency": 2.0})
        self.assertIsNone(result["tps_decode"])
        self.assertIn("contract", result["decode_unavailable_reason"])
        self.assertEqual(result["tps_e2e"], 0.5)
        self.assertEqual(result["server_e2e_s"], 10.0)

    def test_service_decode_uses_service_pair_not_client_wall(self):
        result = generate({"e2e_latency": 10.0, "first_token_latency": 2.0}, wall=50.0,
                          contract=bench.SERVER_TIMING_CONTRACT)
        self.assertEqual(result["decode_duration_s"], 8.0)
        self.assertEqual(result["decode_tokens"], 9)
        self.assertEqual(result["tps_decode"], 9.0 / 8.0)
        self.assertEqual(result["tps_e2e"], 10.0 / 50.0)
        self.assertEqual(result["e2e"], 50.0)
        self.assertEqual(result["timing_contract_origin"], "operator_declared")

    def test_service_ttft_with_only_client_e2e_is_not_subtracted(self):
        result = generate({"first_token_latency": 2.0}, wall=10.0,
                          contract=bench.SERVER_TIMING_CONTRACT)
        self.assertIsNone(result["tps_decode"])
        self.assertEqual(result["decode_unavailable_reason"], "missing_or_invalid_service_e2e_latency")
        self.assertEqual(result["tps_e2e"], 1.0)

    def test_client_ttft_field_cannot_be_used_as_service_pair(self):
        result = generate({"e2e_latency": 10.0, "client_ttft": 1.0},
                          contract=bench.SERVER_TIMING_CONTRACT, field="client_ttft")
        self.assertIsNone(result["ttft"])
        self.assertIsNone(result["tps_decode"])

    def test_explicit_response_contract_and_alias(self):
        result = generate({"e2e_latency": 8.0, "time_to_first_token": 2.0,
                           "timing_contract": bench.SERVER_TIMING_CONTRACT}, field="time_to_first_token")
        self.assertEqual(result["tps_decode"], 1.5)
        self.assertEqual(result["timing_contract_origin"], "response.meta_info.timing_contract")

    def test_invalid_intervals_counts_and_nonfinite_values_are_null(self):
        for e2e, ttft, count in ((2.0, 2.0, 10), (1.0, 2.0, 10), (5.0, 1.0, 1),
                                  (5.0, 1.0, None), (float("nan"), 1.0, 10),
                                  (5.0, float("inf"), 10), (True, 1.0, 10)):
            with self.subTest(e2e=e2e, ttft=ttft, count=count):
                result = generate({"e2e_latency": e2e, "first_token_latency": ttft,
                                   "completion_tokens": count}, contract=bench.SERVER_TIMING_CONTRACT)
                self.assertIsNone(result["tps_decode"])
                self.assertIsNotNone(result["decode_unavailable_reason"])

    def test_raw_acceptance_metadata_is_retained_without_invented_denominator(self):
        result = generate({"spec_accept_length": 0.0, "spec_accept_rate": 0.4,
                           "spec_num_verify": 12, "completion_tokens": 0})
        self.assertEqual(result["accept_len"], 0.0)
        self.assertEqual(result["accept_metadata"]["spec_num_verify"], 12)
        self.assertEqual(result["raw_response"]["text"], "answer")
        self.assertEqual(result["tps_e2e"], 0.0)

    def test_summary_does_not_cherry_pick_missing_decode_trials(self):
        summary = bench.summarize_runs("BS1", [
            {"tps_decode": 200.0, "tps_e2e": 100.0, "accept_len": 0.0},
            {"tps_decode": None, "tps_e2e": 150.0, "accept_len": 2.0,
             "decode_unavailable_reason": "missing"},
            {"tps_decode": 240.0, "tps_e2e": 140.0, "accept_len": 1.0}])
        self.assertIsNone(summary["median_decode_tps"])
        self.assertEqual(summary["median_e2e_tps"], 140.0)
        self.assertEqual(summary["median_accept_len"], 1.0)
        self.assertEqual(summary["decode_available_count"], 2)
        self.assertIn("missing", summary["decode_unavailable_reasons"])

    def test_prefill_is_request_proxy_not_service_prefill_or_ttft(self):
        item = generate({"completion_tokens": 1, "e2e_latency": 1.0, "prefill_latency": 0.5}, wall=4.0)
        fn = mock.Mock(return_value=item)
        result = bench.run_prefill(8, ids=list(range(8)), gen_fn=fn)
        self.assertEqual(result["prefill_request_tokens_per_s"], 2.0)
        self.assertIsNone(result["pure_prefill_tokens_per_s"])
        self.assertIsNone(result["ttft"])
        self.assertEqual(fn.call_args.kwargs["timeout"], 3600)
        self.assertEqual(fn.call_args.args[0]["sampling_params"]["max_new_tokens"], 1)

    def test_mfu_has_both_model_denominators_and_labels_proxy(self):
        estimate = bench.mfu_estimate({"median_prefill_request_tokens_per_s": 16000.0})
        self.assertAlmostEqual(estimate["mfu_vs_510_3_harmonic_pct"], 16000 * 8.688 / 1000 / 510.3 * 100)
        self.assertAlmostEqual(estimate["mfu_vs_624_int8_pct"], 16000 * 8.688 / 1000 / 624 * 100)
        self.assertIn("not measured", estimate["basis"])
        self.assertIsNone(bench.mfu_estimate({})["estimated_tflops_on_request_wall"])


class ConcurrencyTests(unittest.TestCase):
    def test_batch_rate_uses_whole_wall_and_never_subtracts_relative_ttft(self):
        def fake(_payload):
            return {"status": "ok", "comp": 10, "ttft": 0.25,
                    "tps_decode": 20.0, "accept_len": 2.5}
        with mock.patch.object(bench.time, "perf_counter", side_effect=[10.0, 12.0]):
            result = bench.run_concurrent(4, gen_fn=fake)
        self.assertEqual(result["wall_tps"], 20.0)
        self.assertEqual(result["tps_e2e"], 40 / 2.0)
        self.assertIsNone(result["tps_decode"])
        self.assertIsNone(result["gpu_effective_batch_size"])
        self.assertIn("relative TTFT", result["decode_unavailable_reason"])
        self.assertEqual(len(result["requests"]), 4)
        self.assertTrue(all(item["tps_decode"] == 20.0 for item in result["requests"]))

    def test_failures_collect_all_requests_and_do_not_report_partial_batch_as_success(self):
        finished = []
        lock = threading.Lock()
        def fake(payload):
            index = (payload["input_ids"][0] - 1000) // 7
            with lock:
                finished.append(index)
            if index == 1:
                raise TimeoutError("request timeout")
            return {"status": "ok", "comp": 10, "accept_len": None}
        result = bench.run_concurrent(4, gen_fn=fake)
        self.assertEqual(sorted(finished), [0, 1, 2, 3])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["known_completion_tokens"], 30)
        self.assertIsNone(result["tot_tok"])
        self.assertIsNone(result["wall_tps"])
        self.assertEqual(result["requests"][1]["error"]["type"], "TimeoutError")


class ProvenanceTests(unittest.TestCase):
    def test_explicit_none_identifies_no_mtp_but_absence_does_not(self):
        known = bench.capture_provenance(no_mtp_info())
        self.assertEqual(known["mode"], "no_mtp")
        unknown = bench.capture_provenance({"server_args": {"model_path": "/model"}})
        self.assertEqual(unknown["mode"], "unknown")
        with self.assertRaisesRegex(RuntimeError, "Cannot identify"):
            bench.validate_provenance(unknown)

    def test_conflicting_mode_and_wrong_expected_mode_fail(self):
        info = no_mtp_info(speculative_algorithm="NEXTN")
        with self.assertRaisesRegex(RuntimeError, "conflicting"):
            bench.validate_provenance(bench.capture_provenance(info))
        with self.assertRaisesRegex(RuntimeError, "Expected mode"):
            bench.validate_provenance(bench.capture_provenance(no_mtp_info()), expected_mode="mtp")

    def test_config_and_process_changes_fail_but_runtime_counters_do_not(self):
        before = bench.capture_provenance(no_mtp_info(num_requests=1))
        same = bench.capture_provenance(no_mtp_info(num_requests=25))
        bench.validate_provenance(same, before)
        new_pid = bench.capture_provenance(no_mtp_info(pid=101))
        with self.assertRaisesRegex(RuntimeError, "process identity"):
            bench.validate_provenance(new_pid, before)
        modified = no_mtp_info()
        modified["server_args"]["kv_cache_dtype"] = "fp4_mx_block16"
        with self.assertRaisesRegex(RuntimeError, "configuration"):
            bench.validate_provenance(bench.capture_provenance(modified), before)

    def test_draft_steps_are_checked_and_credentials_are_redacted(self):
        info = {"server_args": {"speculative_algorithm": "NEXTN", "speculative_num_steps": 3,
                    "speculative_num_draft_tokens": 4, "api_key": "do-not-save", "model_path": "/model"}}
        observed = bench.capture_provenance(info)
        bench.validate_provenance(observed, expected_mode="mtp", expected_steps=3, expected_draft_tokens=4)
        self.assertEqual(observed["raw_server_info"]["server_args"]["api_key"], "<REDACTED>")
        self.assertNotIn("do-not-save", json.dumps(observed))
        self.assertFalse(observed["process_identity_available"])
        with self.assertRaisesRegex(RuntimeError, "speculative_num_steps"):
            bench.validate_provenance(observed, expected_steps=4)

    def test_default_workloads_and_repetitions_are_preserved(self):
        args = bench.parse_args([])
        self.assertEqual(args.reps, 3)
        self.assertEqual(args.prefill_reps, 3)
        self.assertEqual(args.concurrency_values, [4, 8, 16, 24, 32, 48])
        self.assertEqual(args.prefill_values, [1024, 4096, 8192, 32768, 90000, 176000, 1000000])
        self.assertFalse(args.allow_reuse_prefix_cache)
        self.assertIsNone(args.timing_contract)

    def test_flush_refusal_is_not_silently_accepted(self):
        fake = mock.MagicMock()
        fake.status = 200
        fake.read.return_value = b'{"success": false}'
        fake.__enter__.return_value = fake
        with mock.patch.object(bench.urllib.request, "urlopen", return_value=fake):
            with self.assertRaisesRegex(RuntimeError, "refused"):
                bench.flush()


class PowerTests(unittest.TestCase):
    def test_gpu_selection_timeout_and_device_identity_are_explicit(self):
        runner = mock.Mock(return_value="1, GPU-test, 230.5, 1410, 1215, 70000\n")
        result = bench._smi_sample("GPU-test", 0.7, runner)
        command = runner.call_args.args[0]
        self.assertIn("--id=GPU-test", command)
        self.assertEqual(runner.call_args.kwargs["timeout"], 0.7)
        self.assertEqual(result["gpu_uuid"], "GPU-test")
        self.assertEqual(result["power_w"], 230.5)
        self.assertEqual(result["memory_used_mib"], 70000.0)

    def test_multi_gpu_output_is_rejected_instead_of_taking_first(self):
        output = "0, GPU-a, 200, 1410, 1200, 60000\n1, GPU-b, 250, 1410, 1200, 60000\n"
        with self.assertRaisesRegex(ValueError, "exactly one"):
            bench._smi_sample("0", runner=lambda *args, **kwargs: output)

    def test_summary_reports_sparse_sampled_observations_and_end_crossing(self):
        monitor = bench.PowerMonitor()
        monitor._start, monitor._end = 10.0, 11.0
        monitor.samples = [
            {"query_start_offset_s": 0.1, "query_end_offset_s": 0.15,
             "power_w": 200.0, "sm_clock_mhz": 1400.0},
            {"query_start_offset_s": 0.6, "query_end_offset_s": 0.65,
             "power_w": 250.0, "sm_clock_mhz": 1410.0},
            {"query_start_offset_s": 0.99, "query_end_offset_s": 1.1,
             "power_w": 400.0, "sm_clock_mhz": 1410.0}]
        summary = monitor.summary()
        self.assertEqual(summary["sampled_median_w"], 225.0)
        self.assertEqual(summary["sampled_max_w"], 250.0)
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["query_count"], 3)
        self.assertTrue(summary["coverage"]["sparse"])
        self.assertEqual(summary["coverage"]["sample_span_s"], 0.5)
        self.assertNotIn("steady_median_w", summary)
        self.assertNotIn("peak_w", summary)
        self.assertEqual(len(summary["raw_samples"]), 3)

    def test_monitor_recovers_error_and_joins_thread_on_workload_failure(self):
        attempted = threading.Event()
        def timeout_runner(*args, **kwargs):
            attempted.set()
            raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])
        monitor = bench.PowerMonitor(interval=0.01, command_timeout=0.1, runner=timeout_runner)
        with self.assertRaisesRegex(RuntimeError, "workload failed"):
            with monitor:
                self.assertTrue(attempted.wait(1.0))
                raise RuntimeError("workload failed")
        summary = monitor.summary()
        self.assertTrue(summary["thread_joined"])
        self.assertFalse(monitor._th.is_alive())
        self.assertIsNone(summary["sampled_median_w"])
        self.assertTrue(any(error["type"] == "TimeoutExpired" for error in summary["errors"]))
        self.assertIsNotNone(summary["started_at_utc"])
        self.assertIsNotNone(summary["finished_at_utc"])

    def test_monitor_disabled_never_spawns_nvidia_smi(self):
        with mock.patch.object(bench.subprocess, "check_output", side_effect=AssertionError("real GPU call")):
            with bench.PowerMonitor(enabled=False) as monitor:
                pass
        self.assertTrue(monitor.summary()["thread_joined"])
        self.assertEqual(monitor.summary()["sample_count"], 0)

    def test_snapshot_records_power_and_cgroup_failures(self):
        with mock.patch.object(bench, "_smi_sample", side_effect=subprocess.TimeoutExpired("nvidia-smi", 0.1)), \
             mock.patch("builtins.open", side_effect=OSError("cgroup unavailable")):
            sample = bench.sample_power_and_mem("2", 0.1)
        self.assertEqual(sample["selected_gpu"], "2")
        self.assertEqual(len(sample["errors"]), 3)
        self.assertIsNone(sample["anon_bytes"])
        self.assertIsNone(sample["oom_kill"])


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        # Stay inside the delegated workspace; do not use system TEMP.
        self.temp = tempfile.TemporaryDirectory(prefix="bench_v105_", dir=ROOT / "tests")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def args(self, *extras):
        return bench.parse_args(["--out", str(self.root / "report.json"), "--no-power",
            "--reps", "1", "--prefill-reps", "2", "--prefill", "8,16", "--concurrencies", "2", *extras])

    def test_atomic_checkpoint_serialization_and_replace_failures_keep_previous_json(self):
        path = self.root / "report.json"
        bench.save_report({"status": "old", "runs": [1]}, path)
        original = path.read_text(encoding="utf-8")
        with self.assertRaises(ValueError):
            bench.save_report({"bad": float("nan")}, path)
        self.assertEqual(path.read_text(encoding="utf-8"), original)
        with mock.patch.object(bench.os, "replace", side_effect=OSError("disk failure")):
            with self.assertRaisesRegex(OSError, "disk failure"):
                bench.save_report({"status": "new"}, path)
        self.assertEqual(path.read_text(encoding="utf-8"), original)
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_input_ids_are_persisted_exactly_and_random_state_is_not_modified(self):
        global_state = bench.random.getstate()
        ids = bench.make_ids(16, self.root)
        self.assertEqual(ids, bench.make_ids(16, self.root))
        self.assertEqual(global_state, bench.random.getstate())
        self.assertEqual(json.loads((self.root / "ids_16.json").read_text(encoding="utf-8")), ids)
        self.assertEqual(bench.request_descriptor({"input_ids": ids})["input_ids_sha256"], bench._digest(ids))

    def test_measurement_raw_response_is_saved_before_changed_server_rejects_it(self):
        session = bench.BenchmarkSession(self.args())
        before = bench.capture_provenance(no_mtp_info())
        changed = bench.capture_provenance(no_mtp_info(pid=101))
        session.reference = before
        raw = generate({"completion_tokens": 2}, wall=1.0)
        with mock.patch.object(bench, "capture_provenance", side_effect=[before, changed]), \
             mock.patch.object(bench, "flush", return_value={"http_status": 200}):
            with self.assertRaisesRegex(RuntimeError, "process identity"):
                session.measure("test", lambda: raw, {"text": "x"})
        saved = json.loads(Path(session.args.out).read_text(encoding="utf-8"))
        record = saved["measurements"][0]
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["result"]["raw_response"]["text"], "answer")
        self.assertEqual(saved["provenance_failures"][0]["observed"]["process_identity"]["pid"], 101)

    def test_flush_error_is_saved_and_prevents_measurement(self):
        session = bench.BenchmarkSession(self.args())
        fn = mock.Mock()
        with mock.patch.object(bench, "capture_provenance", return_value=bench.capture_provenance(no_mtp_info())), \
             mock.patch.object(bench, "flush", side_effect=RuntimeError("flush failed")):
            with self.assertRaisesRegex(RuntimeError, "flush failed"):
                session.measure("test", fn)
        fn.assert_not_called()
        saved = json.loads(Path(session.args.out).read_text(encoding="utf-8"))
        self.assertEqual(saved["measurements"][0]["error"]["message"], "flush failed")

    def test_repeated_cold_prefill_and_all_single_prompts_are_kept_on_later_failure(self):
        session = bench.BenchmarkSession(self.args())
        calls = []
        def fake_generate(payload, timeout=900):
            calls.append(copy.deepcopy(payload))
            ids = payload.get("input_ids", [])
            if len(ids) == 16:
                raise RuntimeError("simulated long prefill OOM")
            raw = response({"completion_tokens": payload["sampling_params"]["max_new_tokens"], "cached_tokens": 0})
            return bench.gen_one(payload, post_fn=lambda *a, **kw: (raw, 2.0))
        with mock.patch.object(bench, "capture_provenance", return_value=bench.capture_provenance(no_mtp_info())), \
             mock.patch.object(bench, "flush", return_value={"http_status": 200}) as flush_fn, \
             mock.patch.object(bench, "sample_power_and_mem", return_value={"mocked": True}), \
             mock.patch.object(session, "generate", side_effect=fake_generate):
            with self.assertRaisesRegex(RuntimeError, "long prefill OOM"):
                session.run()
        saved = json.loads(Path(session.args.out).read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["mode_label"], "A1_NO_MTP")
        for name in ("bs1_synth", "bs1_real_zh", "bs1_real_code"):
            self.assertEqual(saved[name]["run_count"], 1)
            self.assertIn("raw_response", saved[name]["runs"][0])
        self.assertIn("C2", saved["concurrency"])
        self.assertEqual(saved["prefill"][0]["completed_repetitions"], 2)
        self.assertEqual(saved["prefill"][0]["cache_policy"], "flush_before_each_request")
        self.assertEqual(saved["prefill"][0]["median_prefill_request_tokens_per_s"], 4.0)
        self.assertEqual(len([p for p in calls if len(p.get("input_ids", [])) == 8]), 2)
        self.assertEqual(flush_fn.call_count, len(saved["measurements"]))
        self.assertEqual(saved["measurements"][-1]["status"], "failed")
        self.assertIn("OOM", saved["measurements"][-1]["error"]["message"])
        self.assertIsNone(saved["concurrency"]["C2"]["median_decode_tps"])

    def test_cache_reuse_requires_explicit_flag_and_skips_flush(self):
        session = bench.BenchmarkSession(self.args("--allow-reuse-prefix-cache"))
        with mock.patch.object(bench, "capture_provenance", return_value=bench.capture_provenance(no_mtp_info())), \
             mock.patch.object(bench, "flush") as flush_fn:
            session.measure("reuse", lambda: generate({"cached_tokens": 128}), cold_cache=False)
        flush_fn.assert_not_called()
        saved = json.loads(Path(session.args.out).read_text(encoding="utf-8"))
        self.assertEqual(saved["measurements"][0]["cache_policy"], "prefix_reuse_allowed")

    def test_reported_cache_hit_after_flush_fails_and_preserves_response(self):
        session = bench.BenchmarkSession(self.args())
        with mock.patch.object(bench, "capture_provenance", return_value=bench.capture_provenance(no_mtp_info())), \
             mock.patch.object(bench, "flush", return_value={"http_status": 200}):
            with self.assertRaisesRegex(RuntimeError, "cached tokens"):
                session.measure("cold", lambda: generate({"cached_tokens": 5}))
        saved = json.loads(Path(session.args.out).read_text(encoding="utf-8"))
        self.assertEqual(saved["measurements"][0]["result"]["raw_response"]["meta_info"]["cached_tokens"], 5)

    def test_save_error_is_exposed_and_does_not_start_work(self):
        session = bench.BenchmarkSession(self.args())
        fn = mock.Mock()
        with mock.patch.object(bench, "save_report", side_effect=OSError("storage unavailable")):
            with self.assertRaisesRegex(RuntimeError, "Cannot checkpoint"):
                session.measure("never-run", fn)
        fn.assert_not_called()
        self.assertEqual(session.report["errors"][0]["stage"], "save_report")


if __name__ == "__main__":
    unittest.main()
