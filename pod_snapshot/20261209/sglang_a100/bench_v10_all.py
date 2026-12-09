#!/usr/bin/env python3
"""V10.5 single-server benchmark with explicit measurement contracts.

Preserves synthetic/Chinese/code single streams, C4/C8/C16/C24/C32/C48,
seven prefill lengths, three-run medians, model MFU estimates, power/cgroup
observations, and speculative acceptance metadata. No GPU libraries are imported.

Default rates use the client's request/batch wall clock. Service decode rates are
only computed with --timing-contract server-request-elapsed-seconds: the operator
must have verified that e2e_latency and the selected first-token field are elapsed
seconds from the SAME service request origin, ending at last/first token. This is
an explicit operator declaration, not proof inferred from similar field names.
prefill_latency is never TTFT. Missing/invalid contracts yield null plus a reason.
Power numbers are sampled observations, not guaranteed steady power or true peaks.
"""
import argparse
import concurrent.futures
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

BASE = "http://127.0.0.1:30000"


def _admin_headers():
    key = os.environ.get("SGLANG_ADMIN_API_KEY", "").strip()
    if not key and os.path.isfile("/data/.sglang_admin_key"):
        key = open("/data/.sglang_admin_key").read().strip()
    return {"Authorization": f"Bearer {key}"} if key else {}

SERVER_TIMING_CONTRACT = "server-request-elapsed-seconds"
TTFT_FIELDS = ("first_token_latency", "time_to_first_token", "ttft")
DEFAULT_CONCURRENCIES = "4,8,16,24,32,48"
DEFAULT_PREFILL = "1024,4096,8192,32768,90000,176000,1000000"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _number(value, minimum=0.0, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < minimum or (not allow_zero and number == minimum):
        return None
    return number


def _count(value):
    number = _number(value, allow_zero=True)
    return int(number) if number is not None and number.is_integer() else None


def _error(exc):
    result = {"type": type(exc).__name__, "message": str(exc)}
    if isinstance(exc, urllib.error.HTTPError):
        result["http_status"] = exc.code
        try:
            result["response_body"] = exc.read().decode("utf-8", errors="replace")
        except Exception as body_exc:
            result["response_body_error"] = str(body_exc)
    return result


def post(path, payload, timeout=3600):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    elapsed = time.perf_counter() - t0
    return json.loads(body), elapsed


def flush():
    req = urllib.request.Request(
        BASE + "/flush_cache", data=b"{}", headers={"Content-Type": "application/json", **_admin_headers()}
    )
    started = utc_now()
    with urllib.request.urlopen(req, timeout=30) as response:
        body = response.read().decode("utf-8", errors="replace")
        status = response.status
    if status != 200:
        raise RuntimeError(f"/flush_cache returned HTTP {status}: {body}")
    try:
        parsed = json.loads(body) if body.strip() else None
    except ValueError:
        parsed = body
    if parsed is False or (isinstance(parsed, dict) and
                           (parsed.get("success") is False or parsed.get("status") in ("error", "failed"))):
        raise RuntimeError(f"/flush_cache refused to flush: {body}")
    return {"requested_at_utc": started, "http_status": status, "response": parsed,
            "meaning": "flush acknowledged; reported cache hits are checked when available"}


def get_server_info():
    req = urllib.request.Request(BASE + "/get_server_info", method="GET")
    with urllib.request.urlopen(req, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"/get_server_info returned HTTP {response.status}")
        info = json.loads(response.read().decode("utf-8"))
    if not isinstance(info, dict):
        raise ValueError("/get_server_info must return a JSON object")
    return info


def _redact(value):
    """Persist full provenance without leaking common credential fields."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            normalized = str(key).lower().replace("-", "_")
            sensitive = any(part in normalized for part in (
                "api_key", "password", "secret", "authorization", "access_token", "hf_token"))
            result[key] = "<REDACTED>" if sensitive else _redact(item)
        return result
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _reported(info, field):
    args = info.get("server_args")
    sources = []
    if isinstance(args, dict) and field in args:
        sources.append(("server_args." + field, args[field]))
    if field in info:
        sources.append((field, info[field]))
    return sources


def _mode_algorithm(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("speculative_algorithm must be an explicit string or null")
    value = value.strip().upper()
    return None if value in ("", "NONE", "NULL", "DISABLED") else value


def capture_provenance(info=None):
    info = get_server_info() if info is None else info
    sources = _reported(info, "speculative_algorithm")
    problems = []
    algorithm = None
    if not sources:
        problems.append("speculative_algorithm is absent; absence does not prove no MTP")
    else:
        try:
            values = [_mode_algorithm(value) for _, value in sources]
            if any(value != values[0] for value in values):
                problems.append("conflicting speculative_algorithm values")
            else:
                algorithm = values[0]
        except ValueError as exc:
            problems.append(str(exc))
    mode = "unknown" if problems else ("no_mtp" if algorithm is None else
                                        "mtp" if algorithm == "NEXTN" else "other_speculative")
    args = info.get("server_args")
    stable = {"server_args": _redact(args) if isinstance(args, dict) else None}
    # Volatile counters/latencies in server_info must not change the config digest.
    for field in ("model_path", "model_id", "model", "served_model_name", "model_revision",
                  "revision", "version", "git_hash", "speculative_algorithm", "speculative_num_steps",
                  "speculative_num_draft_tokens", "kv_cache_dtype", "max_total_num_tokens",
                  "context_length", "chunked_prefill_size", "max_running_requests"):
        if field in info:
            stable[field] = _redact(info[field])
    process_identity = {field: info[field] for field in
                        ("pid", "server_pid", "server_id", "instance_id", "start_time", "server_start_time")
                        if field in info and info[field] is not None}
    return {
        "observed_at_utc": utc_now(), "base": BASE, "endpoint": "/get_server_info",
        "mode": mode, "algorithm": algorithm, "mode_errors": problems,
        "mode_sources": [{"field": key, "value": value} for key, value in sources],
        "configuration_sha256": _digest(stable),
        "process_identity": process_identity,
        "process_identity_available": bool(process_identity),
        "identity_limit": None if process_identity else "endpoint exposes no process identity; identical-config restarts cannot be ruled out",
        "raw_server_info": _redact(info),
    }


def validate_provenance(observed, reference=None, expected_mode="auto", expected_steps=None,
                        expected_draft_tokens=None):
    if observed["mode"] == "unknown":
        raise RuntimeError("Cannot identify serving mode: " + "; ".join(observed["mode_errors"]))
    if expected_mode != "auto" and observed["mode"] != expected_mode:
        raise RuntimeError(f"Expected mode {expected_mode}, observed {observed['mode']}")
    info = observed["raw_server_info"]
    for field, expected in (("speculative_num_steps", expected_steps),
                            ("speculative_num_draft_tokens", expected_draft_tokens)):
        if expected is not None:
            values = _reported(info, field)
            if not values or any(value != expected for _, value in values):
                raise RuntimeError(f"Expected {field}={expected}, observed {values}")
    if reference is not None:
        if observed["configuration_sha256"] != reference["configuration_sha256"]:
            raise RuntimeError("Serving configuration changed during benchmark")
        if observed["process_identity"] != reference["process_identity"]:
            raise RuntimeError("Serving process identity changed during benchmark")
    return observed


def _extract_ttft(meta, field=None):
    """Read service first-token durations only; prefill_latency is a different metric."""
    fields = (field,) if field is not None else TTFT_FIELDS
    for key in fields:
        if key not in TTFT_FIELDS:
            continue
        value = _number(meta.get(key))
        if value is not None:
            return value
    return None


def gen_one(payload, timeout=900, post_fn=None, timing_contract=None,
            server_ttft_field="first_token_latency"):
    fn = post_fn or post
    started_utc = utc_now()
    start = time.perf_counter()
    data, wall = fn("/generate", payload, timeout=timeout)
    end = time.perf_counter()
    if not isinstance(data, dict):
        raise ValueError("/generate must return a JSON object for an individual request")
    meta = data.get("meta_info")
    meta = meta if isinstance(meta, dict) else {}
    wall = _number(wall)
    comp = _count(meta.get("completion_tokens"))
    service_e2e = _number(meta.get("e2e_latency"))
    ttft = _extract_ttft(meta, server_ttft_field)
    declared = timing_contract
    # A real endpoint may supply this contract itself. Never infer it from latency names.
    if declared is None and meta.get("timing_contract") == SERVER_TIMING_CONTRACT:
        declared = SERVER_TIMING_CONTRACT
        contract_origin = "response.meta_info.timing_contract"
    else:
        contract_origin = "operator_declared" if declared else None
    reason = None
    duration = None
    rate = None
    decode_tokens = None
    if declared != SERVER_TIMING_CONTRACT:
        reason = "no_verified_same_origin_service_timing_contract"
    elif service_e2e is None:
        reason = "missing_or_invalid_service_e2e_latency"
    elif ttft is None:
        reason = "missing_or_invalid_service_first_token_latency"
    elif comp is None or comp <= 1:
        reason = "completion_tokens_missing_or_not_greater_than_one"
    elif service_e2e <= ttft:
        reason = "service_e2e_not_greater_than_service_ttft"
    else:
        duration = service_e2e - ttft
        decode_tokens = comp - 1
        rate = decode_tokens / duration
    return {
        "status": "ok", "request_started_at_utc": started_utc,
        "client_started_perf_s": start, "client_finished_perf_s": end,
        "wall": wall, "client_wall_s": wall, "e2e": wall,
        "e2e_source": "client_http_full_response_wall",
        "server_e2e_s": service_e2e, "ttft": ttft, "ttft_source":
        ("response.meta_info." + server_ttft_field) if ttft is not None else None,
        "ttft_available": ttft is not None, "comp": comp,
        "tps_decode": rate, "decode_duration_s": duration, "decode_tokens": decode_tokens,
        "decode_unavailable_reason": reason,
        "decode_definition": "(completion_tokens-1)/(service_e2e-service_ttft); service request interval, not GPU kernel throughput",
        "timing_contract": declared, "timing_contract_origin": contract_origin,
        "tps_e2e": comp / wall if comp is not None and wall is not None else None,
        "e2e_unavailable_reason": None if comp is not None and wall is not None else "missing_or_invalid_completion_count_or_client_wall",
        "accept_len": meta.get("spec_accept_length"),
        "accept_rate": meta.get("spec_accept_rate"),
        "accept_metadata": {key: value for key, value in meta.items() if "spec" in key or "accept" in key},
        "accept_definition": "as reported by server; acceptance denominator not inferred",
        "raw_response": data,
    }


def _smi_sample(gpu="0", timeout=2.0, runner=None):
    command = ["nvidia-smi", "--id=" + str(gpu),
               "--query-gpu=index,uuid,power.draw,clocks.sm,clocks.mem,memory.used",
               "--format=csv,noheader,nounits"]
    output = (runner or subprocess.check_output)(command, text=True, timeout=timeout)
    rows = [row for row in csv.reader(io.StringIO(output)) if row and any(item.strip() for item in row)]
    if len(rows) != 1 or len(rows[0]) != 6:
        raise ValueError("Expected exactly one selected GPU and six nvidia-smi fields")
    index, gpu_uuid, power, sm, mem_clock, memory = [item.strip() for item in rows[0]]
    def numeric(text):
        try:
            value = float(text)
        except ValueError:
            return None
        return value if math.isfinite(value) and value >= 0 else None
    return {"selected_gpu": str(gpu), "gpu_index": index, "gpu_uuid": gpu_uuid,
            "power_w": numeric(power), "sm_clock_mhz": numeric(sm),
            "mem_clock_mhz": numeric(mem_clock), "memory_used_mib": numeric(memory),
            "raw_csv": output.strip()}


class PowerMonitor:
    """Bounded nvidia-smi sampling; reports observed samples, never a true peak."""

    def __init__(self, interval=0.5, gpu="0", command_timeout=2.0, runner=None, enabled=True):
        if interval <= 0 or command_timeout <= 0:
            raise ValueError("power interval and command timeout must be positive")
        self.interval = interval
        self.gpu = str(gpu)
        self.command_timeout = command_timeout
        self.runner = runner
        self.enabled = enabled
        self.samples = []
        self.errors = []
        self._stop = threading.Event()
        self._th = None
        self._start = self._end = None
        self.started_at_utc = self.finished_at_utc = None

    def _poll(self):
        while not self._stop.is_set():
            begin = time.perf_counter()
            stamp = utc_now()
            try:
                sample = _smi_sample(self.gpu, self.command_timeout, self.runner)
                finish = time.perf_counter()
                sample.update({"timestamp_utc": stamp, "query_start_offset_s": begin - self._start,
                               "query_end_offset_s": finish - self._start,
                               "query_duration_s": finish - begin})
                self.samples.append(sample)
                if sample["power_w"] is None:
                    self.errors.append({"timestamp_utc": stamp, "type": "UnavailablePower",
                                        "message": "nvidia-smi power.draw is not a finite numeric sample"})
            except Exception as exc:
                self.errors.append({"timestamp_utc": stamp, **_error(exc)})
            self._stop.wait(self.interval)

    def __enter__(self):
        if self._start is not None:
            raise RuntimeError("PowerMonitor instances may only be started once")
        self._start = time.perf_counter()
        self.started_at_utc = utc_now()
        if self.enabled:
            self._th = threading.Thread(target=self._poll, name="bench-power-sampler", daemon=False)
            self._th.start()
        return self

    def __exit__(self, *args):
        # Mark workload end before joining an in-flight bounded query.
        self._end = time.perf_counter()
        self.finished_at_utc = utc_now()
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=self.command_timeout + 2.0)
            if self._th.is_alive():
                raise RuntimeError("Power sampler did not stop after bounded subprocess timeout")

    def summary(self):
        end = self._end if self._end is not None else time.perf_counter()
        duration = max(0.0, end - self._start) if self._start is not None else 0.0
        # A query crossing workload end is retained raw, but not used in workload statistics.
        included = [sample for sample in self.samples if
                    sample["query_end_offset_s"] <= duration and sample["power_w"] is not None]
        offsets = [sample["query_start_offset_s"] for sample in included]
        span = max(0.0, offsets[-1] - offsets[0]) if offsets else 0.0
        gaps = [right - left for left, right in zip(offsets, offsets[1:])]
        return {
            "enabled": self.enabled, "selected_gpu": self.gpu,
            "interval_s": self.interval, "command_timeout_s": self.command_timeout,
            "started_at_utc": self.started_at_utc, "finished_at_utc": self.finished_at_utc,
            "window_s": duration, "sample_count": len(included), "query_count": len(self.samples),
            "sampled_median_w": statistics.median(s["power_w"] for s in included) if included else None,
            "sampled_max_w": max((s["power_w"] for s in included), default=None),
            "sampled_median_sm_clock_mhz": statistics.median(s["sm_clock_mhz"] for s in included
                if s["sm_clock_mhz"] is not None) if any(s["sm_clock_mhz"] is not None for s in included) else None,
            "coverage": {"first_sample_offset_s": offsets[0] if offsets else None,
                         "last_sample_offset_s": offsets[-1] if offsets else None,
                         "sample_span_s": span, "sample_span_fraction": min(span / duration, 1.0) if duration else None,
                         "max_gap_s": max(gaps) if gaps else None,
                         "sparse": len(included) < 3 or span < duration * 0.8},
            "limitation": "discrete nvidia-smi observations; sampling cannot establish steady state or the true peak; end-crossing queries excluded",
            "thread_joined": self._th is None or not self._th.is_alive(),
            "errors": list(self.errors), "raw_samples": list(self.samples),
        }


def summarize_runs(label, runs):
    def median_complete(field):
        values = [_number(run.get(field), allow_zero=True) for run in runs]
        return statistics.median(values) if values and all(v is not None for v in values) else None
    dec = median_complete("tps_decode")
    e2e = median_complete("tps_e2e")
    accepts = [_number(run.get("accept_len"), allow_zero=True) for run in runs]
    available_accepts = [v for v in accepts if v is not None]
    return {"label": label, "run_count": len(runs), "median_decode_tps": dec,
            "median_tps": dec, "median_e2e_tps": e2e,
            "decode_available_count": sum(run.get("tps_decode") is not None for run in runs),
            "decode_unavailable_reasons": sorted({run.get("decode_unavailable_reason", "unavailable")
                for run in runs if run.get("tps_decode") is None}),
            "median_accept_len": statistics.median(available_accepts) if available_accepts else None,
            "accept_len_available_count": len(available_accepts), "runs": runs}


def median_run(label, fn, reps=3, on_run=None):
    if reps <= 0:
        raise ValueError("reps must be positive")
    runs = []
    for _ in range(reps):
        runs.append(fn())
        if on_run is not None:
            on_run(runs[-1])
    summary = summarize_runs(label, runs)
    print(f"  [{label}] client_e2e_med={summary['median_e2e_tps']} t/s | "
          f"service_decode_med={summary['median_decode_tps']} t/s", flush=True)
    return summary


def run_concurrent(c, max_tok=256, gen_fn=None):
    if c <= 0:
        raise ValueError("concurrency must be positive")
    generator = gen_fn or gen_one
    def one(index):
        return generator({"input_ids": list(range(1000 + index * 7, 1064 + index * 7)),
                          "sampling_params": {"temperature": 0.0, "max_new_tokens": max_tok,
                                              "ignore_eos": True}})
    results = [None] * c
    begin = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        futures = {pool.submit(one, index): index for index in range(c)}
        for future in concurrent.futures.as_completed(futures):
            index = futures[future]
            try:
                results[index] = {"request_index": index, **future.result()}
            except Exception as exc:
                results[index] = {"request_index": index, "status": "failed", "error": _error(exc)}
    wall = time.perf_counter() - begin
    counts = [_count(result.get("comp")) for result in results]
    complete = all(result.get("status", "ok") == "ok" for result in results) and all(v is not None for v in counts)
    total = sum(counts) if complete else None
    accepts = [_number(result.get("accept_len"), allow_zero=True) for result in results]
    accepts = [value for value in accepts if value is not None]
    return {"status": "ok" if complete else "failed", "c": c, "client_requested_concurrency": c,
            "gpu_effective_batch_size": None, "wall": wall, "client_batch_wall_s": wall,
            "tot_tok": total, "known_completion_tokens": sum(v for v in counts if v is not None),
            "tps_e2e": total / wall if total is not None and wall > 0 else None,
            "wall_tps": total / wall if total is not None and wall > 0 else None,
            "rate_definition": "sum(completed output tokens)/client batch wall, including dispatch, queueing and prefill",
            "tps_decode": None, "decode_unavailable_reason": "no_common_batch_decode_interval; per-request relative TTFT cannot be subtracted from batch wall",
            "accept_len": statistics.mean(accepts) if accepts else None,
            "accept_len_available_count": len(accepts), "requests": results}


def _write_json_atomic(value, destination):
    """A failed write/replace preserves the previous destination JSON."""
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(destination.parent),
                prefix=destination.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name).resolve()
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(destination))
    finally:
        if temporary is not None and temporary.parent == destination.parent and temporary.exists():
            temporary.unlink()


def save_report(report, destination):
    """Atomic checkpoint, including all completed and currently failed trials."""
    report["updated_at_utc"] = utc_now()
    _write_json_atomic(report, destination)


def make_ids(n, directory=None):
    directory = Path(directory or "/tmp/prefill_ids")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ids_{n}.json"
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            ids = json.load(handle)
        if not isinstance(ids, list) or len(ids) != n or any(_count(value) is None for value in ids):
            raise ValueError(f"Invalid cached benchmark input: {path}")
        return ids
    rng = random.Random(1234 + n)
    ids = [rng.randint(1000, 120000) for _ in range(n)]
    # Complete input IDs are persisted once, rather than repeated inside every result.
    _write_json_atomic(ids, path)
    return ids


def request_descriptor(payload):
    result = {key: value for key, value in payload.items() if key != "input_ids"}
    ids = payload.get("input_ids")
    if ids is not None:
        result.update({"input_token_count": len(ids), "input_ids_sha256": _digest(ids)})
        if len(ids) <= 1024:
            result["input_ids"] = ids
    return result


def run_prefill(n, ids=None, gen_fn=None):
    ids = make_ids(n) if ids is None else ids
    if len(ids) != n:
        raise ValueError("Prefill input length does not match requested tokens")
    result = (gen_fn or gen_one)({"input_ids": ids,
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}}, timeout=3600)
    elapsed = result["client_wall_s"]
    return {**result, "tokens": n, "prefill_request_e2e_s": elapsed,
            "prefill_request_tokens_per_s": n / elapsed if elapsed is not None else None,
            "prefill_rate_definition": "input tokens/client full response wall for one output token; includes transport, queue, prefill and first-token generation",
            "pure_prefill_tokens_per_s": None,
            "pure_prefill_unavailable_reason": "no_verified_standalone_prefill_duration_contract"}


def sample_power_and_mem(gpu="0", timeout=2.0, enabled=True):
    result = {"observed_at_utc": utc_now(), "selected_gpu": str(gpu), "gpu": None,
              "anon_bytes": None, "anon_gib": None, "oom_kill": None, "errors": []}
    if enabled:
        try:
            result["gpu"] = _smi_sample(gpu, timeout)
        except Exception as exc:
            result["errors"].append({"source": "nvidia-smi", **_error(exc)})
    for path, key in (("/sys/fs/cgroup/memory.stat", "anon"),
                      ("/sys/fs/cgroup/memory.events", "oom_kill")):
        try:
            with open(path, encoding="utf-8") as handle:
                lines = handle.readlines()
            matches = [line.split()[1] for line in lines if line.startswith(key + " ")]
            if not matches:
                raise ValueError(f"{key} missing from {path}")
            value = int(matches[0])
            if key == "anon":
                result["anon_bytes"] = value
                result["anon_gib"] = value / 2**30
            else:
                result["oom_kill"] = value
        except Exception as exc:
            result["errors"].append({"source": path, **_error(exc)})
    return result


def mfu_estimate(prefill_summary):
    rate = prefill_summary.get("median_prefill_request_tokens_per_s")
    estimated = rate * 8.688 / 1000.0 if rate is not None else None
    return {"model_gflops_per_input_token": 8.688,
            "mixed_reference_tflops": 510.3, "int8_reference_tops": 624.0,
            "estimated_tflops_on_request_wall": estimated,
            "mfu_vs_510_3_harmonic_pct": estimated / 510.3 * 100 if estimated is not None else None,
            "mfu_vs_624_int8_pct": estimated / 624.0 * 100 if estimated is not None else None,
            "basis": "model FLOPs divided by one-token prefill request wall; not measured hardware FLOPs or kernel-only MFU"}


class BenchmarkSession:
    def __init__(self, args):
        self.args = args
        self.reference = None
        self.report = {"schema_version": "v10.5", "run_id": str(uuid.uuid4()),
            "started_at_utc": utc_now(), "status": "running", "arguments": vars(args).copy(),
            "timing_contract_declaration": args.timing_contract,
            "metric_definitions": {
                "e2e": "client full-response wall; no service/client subtraction",
                "decode": "optional same-origin declared service interval, per request only",
                "concurrency": "client batch output/wall; GPU batch and aggregate decode unknown",
                "prefill": "repeated input-token/full-response-wall proxy, default flush each trial",
                "power": "discrete sampled median/max, no true-peak or steady-state claim",
                "bandwidth": "not measured; no inferred byte counter provided"},
            "measurements": [], "warmup": [], "concurrency": {}, "prefill": [], "errors": []}

    def persist(self):
        try:
            save_report(self.report, self.args.out)
        except Exception as exc:
            self.report["errors"].append({"stage": "save_report", **_error(exc)})
            raise RuntimeError(f"Cannot checkpoint benchmark to {self.args.out}: {exc}") from exc

    def provenance(self):
        observed = capture_provenance()
        try:
            validate_provenance(observed, self.reference, self.args.expected_mode,
                                self.args.expected_steps, self.args.expected_draft_tokens)
        except Exception as exc:
            self.report.setdefault("provenance_failures", []).append(
                {"observed": observed, "error": _error(exc)})
            raise
        return observed

    def generate(self, payload, timeout=900):
        return gen_one(payload, timeout=timeout, timing_contract=self.args.timing_contract,
                       server_ttft_field=self.args.server_ttft_field)

    def measure(self, label, function, payload=None, cold_cache=True):
        record = {"label": label, "status": "running", "started_at_utc": utc_now(),
                  "request": request_descriptor(payload) if payload is not None else None,
                  "cache_policy": "flush_before_trial" if cold_cache else "prefix_reuse_allowed"}
        self.report["measurements"].append(record)
        self.persist()
        monitor = PowerMonitor(self.args.power_interval, self.args.gpu,
                               self.args.smi_timeout, enabled=not self.args.no_power)
        try:
            record["provenance_before"] = self.provenance()
            if cold_cache:
                record["flush"] = flush()
            with monitor:
                record["result"] = function()
            record["power"] = monitor.summary()
            # Save the complete raw response before a later identity check can fail.
            self.persist()
            record["provenance_after"] = self.provenance()
            result = record["result"]
            if result.get("status") == "failed":
                raise RuntimeError("One or more concurrent requests failed or lacked completion counts")
            meta = result.get("raw_response", {}).get("meta_info", {})
            cached = meta.get("cached_tokens") if isinstance(meta, dict) else None
            record["reported_cached_tokens"] = cached
            if cold_cache and _count(cached) is not None and cached > 0:
                raise RuntimeError(f"Cold-cache request reported {cached} cached tokens after flush")
            record["status"] = "completed"
            return result
        except BaseException as exc:
            record["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            record["error"] = _error(exc)
            if monitor._start is not None:
                record["power"] = monitor.summary()
            raise
        finally:
            record["finished_at_utc"] = utc_now()
            self.persist()

    def run(self):
        self.persist()
        try:
            self.reference = self.provenance()
            self.report["server_provenance"] = self.reference
            self.report["mode_label"] = {"no_mtp": "A1_NO_MTP", "mtp": "A2_MTP"}.get(
                self.reference["mode"], "OTHER_SPECULATIVE")
            self.report["sys_before"] = sample_power_and_mem(self.args.gpu, self.args.smi_timeout,
                                                            enabled=not self.args.no_power)
            self.persist()
            synth = {"input_ids": list(range(100, 612)), "sampling_params":
                     {"temperature": 0.0, "max_new_tokens": 512, "ignore_eos": True}}
            ids8 = make_ids(8192, self.args.input_dir)
            warmups = [dict(synth, sampling_params={**synth["sampling_params"], "max_new_tokens": 64}),
                       {"input_ids": ids8, "sampling_params": {"temperature": 0.0, "max_new_tokens": 1}}]
            for index, payload in enumerate(warmups):
                result = self.measure(f"warmup_{index}", lambda p=payload: self.generate(p), payload,
                                      cold_cache=not self.args.allow_reuse_prefix_cache)
                self.report["warmup"].append(result)
                self.persist()
            prompts = [("bs1_synth", synth), ("bs1_real_zh", {"text":
                "请系统详细阐述高性能大模型推理引擎在 Ampere A100 架构下如何通过 KV Cache 压缩、投机采样与算子融合突破显存带宽瓶颈，给出数学推导和工程实践细节。",
                "sampling_params": dict(synth["sampling_params"])}), ("bs1_real_code", {"text":
                "Write a complete, production-grade C++20 lock-free MPMC ring buffer with cache-line padding, memory orderings, unit tests, and detailed comments.",
                "sampling_params": dict(synth["sampling_params"])})]
            for label, payload in prompts:
                runs = []
                for repeat in range(self.args.reps):
                    runs.append(self.measure(f"{label}_{repeat + 1}", lambda p=payload: self.generate(p),
                        payload, cold_cache=not self.args.allow_reuse_prefix_cache))
                    self.report[label] = summarize_runs(label, runs)
                    self.persist()
            for c in self.args.concurrency_values:
                runs = []
                for repeat in range(self.args.reps):
                    runs.append(self.measure(f"C{c}_{repeat + 1}",
                        lambda c=c: run_concurrent(c, 256, self.generate),
                        cold_cache=not self.args.allow_reuse_prefix_cache))
                    self.report["concurrency"][f"C{c}"] = summarize_runs(f"C{c}_CLIENT_BATCH", runs)
                    self.persist()
            for n in self.args.prefill_values:
                ids = ids8 if n == 8192 else make_ids(n, self.args.input_dir)
                payload = {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}}
                summary = {"tokens": n, "repetitions_requested": self.args.prefill_reps, "runs": [],
                           "input_ids_file": str((Path(self.args.input_dir) / f"ids_{n}.json").resolve()),
                           "cache_policy": "reuse_allowed" if self.args.allow_reuse_prefix_cache else "flush_before_each_request"}
                self.report["prefill"].append(summary)
                self.persist()
                for repeat in range(self.args.prefill_reps):
                    result = self.measure(f"prefill_{n}_{repeat + 1}",
                        lambda n=n, ids=ids: run_prefill(n, ids, self.generate), payload,
                        cold_cache=not self.args.allow_reuse_prefix_cache)
                    summary["runs"].append(result)
                    rates = [run["prefill_request_tokens_per_s"] for run in summary["runs"]]
                    summary["median_prefill_request_tokens_per_s"] = statistics.median(rates) if all(
                        value is not None for value in rates) else None
                    summary["completed_repetitions"] = len(summary["runs"])
                    if n == 8192:
                        self.report["mfu_8k"] = mfu_estimate(summary)
                    self.persist()
            self.report["server_provenance_after"] = self.provenance()
            self.report["status"] = "completed"
        except BaseException as exc:
            self.report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            self.report["errors"].append({"stage": "benchmark", **_error(exc)})
            raise
        finally:
            self.report["sys_after"] = sample_power_and_mem(self.args.gpu, self.args.smi_timeout,
                                                           enabled=not self.args.no_power)
            self.report["finished_at_utc"] = utc_now()
            self.persist()
        return self.report


def _positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def _positive_float(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--gpu", default="0", help="nvidia-smi GPU index or UUID; passed explicitly to every query")
    parser.add_argument("--concurrencies", default=DEFAULT_CONCURRENCIES)
    parser.add_argument("--prefill", default=DEFAULT_PREFILL)
    parser.add_argument("--reps", type=_positive_int, default=3)
    parser.add_argument("--prefill-reps", type=_positive_int, default=3)
    parser.add_argument("--allow-reuse-prefix-cache", action="store_true",
                        help="Explicitly allow cache reuse; default flushes before every measured trial")
    parser.add_argument("--expected-mode", choices=("auto", "no_mtp", "mtp", "other_speculative"), default="auto")
    parser.add_argument("--expected-steps", type=_positive_int)
    parser.add_argument("--expected-draft-tokens", type=_positive_int)
    parser.add_argument("--timing-contract", choices=(SERVER_TIMING_CONTRACT,), default=None,
                        help="Declare only after verifying service e2e/first-token timers share one origin and seconds unit")
    parser.add_argument("--server-ttft-field", choices=TTFT_FIELDS, default="first_token_latency")
    parser.add_argument("--power-interval", type=_positive_float, default=0.5)
    parser.add_argument("--smi-timeout", type=_positive_float, default=2.0)
    parser.add_argument("--no-power", action="store_true", help="Skip nvidia-smi; cgroup snapshots are still attempted")
    parser.add_argument("--out", default="/opt/logs/bench_v10_all.json")
    parser.add_argument("--input-dir", help="Persistent exact prefill input files; default is OUT.inputs")
    args = parser.parse_args(argv)
    args.base = args.base.rstrip("/")
    if not args.base.startswith(("http://", "https://")):
        parser.error("--base must be an HTTP(S) URL")
    try:
        args.concurrency_values = [_positive_int(item.strip()) for item in args.concurrencies.split(",")]
        args.prefill_values = [_positive_int(item.strip()) for item in args.prefill.split(",")]
    except (ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    args.input_dir = args.input_dir or args.out + ".inputs"
    return args


def main(argv=None):
    global BASE
    args = parse_args(argv)
    BASE = args.base
    report = BenchmarkSession(args).run()
    print("SAVED:", args.out, "mode=", report["mode_label"], "status=", report["status"], flush=True)
    return report


if __name__ == "__main__":
    main()
