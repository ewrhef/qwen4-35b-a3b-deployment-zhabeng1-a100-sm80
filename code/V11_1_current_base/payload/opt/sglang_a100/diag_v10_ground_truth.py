#!/usr/bin/env python3
"""1-command read-only ground-truth diagnostic for running SGLang V10 Pod server.

Inspects:
  1. Actual /proc/<pid>/environ of live sglang launch_server & worker processes
  2. Parsed server_args (replayssm / speculative / deterministic / chunked / mamba / max_total)
  3. Boot log evidence ([LoopUS], [fast_int8], Draft MoE INT8, mem usage, max_total_num_tokens)
  4. Optional (--profile): 3-step BS1 PyTorch profiler summary (Top-15 CUDA kernels +
     cudaGraphLaunch vs cudaLaunchKernel count).
"""
import argparse
import collections
import glob
import gzip
import json
import os
import re
import subprocess
import time
import urllib.request


BASE = "http://127.0.0.1:30000"


def find_sglang_pids():
    try:
        out = subprocess.check_output(["pgrep", "-f", "sglang"], text=True)
        return [int(x) for x in out.split() if x.strip().isdigit()]
    except Exception:
        return []


def _load_admin_key(env_merged: dict) -> str:
    val = (env_merged.get("SGLANG_ADMIN_API_KEY") or os.environ.get("SGLANG_ADMIN_API_KEY") or "").strip()
    if val:
        return val
    p = "/data/.sglang_admin_key"
    if os.path.isfile(p):
        try:
            return open(p, "r", encoding="utf-8").read().strip()
        except OSError:
            return ""
    return ""


def _safe_env_line(key, value):
    if re.search(r"(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", key, re.I):
        return key + "=<REDACTED>"
    return key + "=" + value


def dump_proc_environ():
    print("=== [1] /proc/<pid>/environ Ground Truth (QWEN4|MOE_DP4A|QSA_|SGLANG_) ===")
    env_merged = {}
    rx = re.compile(r"^(QWEN4|MOE_DP4A|QSA_|SGLANG_)")
    for pid in find_sglang_pids():
        p = f"/proc/{pid}/environ"
        try:
            raw = open(p, "rb").read()
            items = [x.decode("utf-8", "replace") for x in raw.split(b"\x00") if x]
            hits = sorted(x for x in items if rx.match(x))
            if hits:
                print(f"-- PID {pid} ({len(hits)} vars) --")
                for h in hits:
                    k, _, v = h.partition("=")
                    env_merged[k] = v
                    print("  " + _safe_env_line(k, v))
        except Exception:
            pass
    return env_merged


def find_latest_log(pattern="/opt/logs/sglang_*.log"):
    cands = sorted(glob.glob(pattern), key=os.path.getmtime)
    return cands[-1] if cands else None


def dump_log_truth(log_path: str):
    print(f"\n=== [2] Log Ground Truth ({log_path}) ===")
    if not log_path or not os.path.exists(log_path):
        print("  (log file not found)")
        return
    txt = open(log_path, encoding="utf-8", errors="replace").read()
    m = re.search(r"server_args=ServerArgs\(([^\n]+)", txt)
    if m:
        print("-- key server_args --")
        for part in m.group(1).split(","):
            ps = part.strip()
            if any(k in ps for k in ("replayssm", "speculative", "deterministic", "chunked", "mamba", "max_total", "kv_cache_dtype", "cuda_graph")):
                print("  " + ps)
    print("-- key boot lines --")
    for ln in txt.splitlines():
        if any(k in ln for k in ("[LoopUS]", "[fast_int8]", "Draft MoE", "quant=", "max_total_num_tokens", "DET8", "Using default MoE")):
            print("  " + ln[:160])


def _trace_files(prof_dir):
    return [path for pattern in ("*.trace.json.gz", "*.trace.json")
            for path in glob.glob(os.path.join(prof_dir, "**", pattern), recursive=True)]


def _new_trace(prof_dir, before, started_at):
    candidates = [path for path in _trace_files(prof_dir)
                  if path not in before and os.path.getmtime(path) >= started_at]
    return max(candidates, key=os.path.getmtime) if candidates else None


def run_bs1_profile(env_merged: dict):
    print("\n=== [3] BS1 3-step PyTorch Profiler ===")
    key = _load_admin_key(env_merged)
    prof_dir = env_merged.get("SGLANG_TORCH_PROFILER_DIR") or os.environ.get("SGLANG_TORCH_PROFILER_DIR", "/data/logs/prof")

    def post(path, d, timeout=120):
        hdr = {"Content-Type": "application/json"}
        if key and path.endswith("profile"):
            hdr["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(BASE + path, data=json.dumps(d).encode(), headers=hdr)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode()
            return json.loads(body) if body.strip() else {}

    # Warmup 1 short call
    post("/generate", {"input_ids": list(range(100, 356)), "sampling_params": {"temperature": 0.0, "max_new_tokens": 8, "ignore_eos": True}})
    before = set(_trace_files(prof_dir))
    t0 = time.perf_counter()
    started_at = time.time()
    post("/start_profile", {"num_steps": 3, "activities": ["CPU", "GPU"]})
    post("/generate", {"input_ids": list(range(100, 612)), "sampling_params": {"temperature": 0.0, "max_new_tokens": 32, "ignore_eos": True}})
    time.sleep(2.5)
    try:
        post("/stop_profile", {})
    except Exception as exc:
        print(f"  stop_profile status unavailable ({type(exc).__name__}); requiring a new trace")
    time.sleep(1.5)
    trace = _new_trace(prof_dir, before, started_at)
    if not trace:
        raise RuntimeError(f"No NEW trace in {prof_dir}; refusing to reuse historical profile")
    print(f"  trace={trace} ({os.path.getsize(trace)/1e6:.2f} MB, elapsed={time.perf_counter()-t0:.2f}s)")
    opener = gzip.open if trace.endswith(".gz") else open
    with opener(trace, "rb") as stream:
        evs = json.load(stream).get("traceEvents", [])
    agg, cnt = collections.Counter(), collections.Counter()
    rt = collections.Counter()
    for e in evs:
        cat = e.get("cat")
        if cat == "kernel":
            agg[e["name"]] += e.get("dur", 0) or 0
            cnt[e["name"]] += 1
        elif cat == "cuda_runtime":
            rt[e["name"]] += 1
    tot = sum(agg.values())
    print(f"  TOTAL kernel={tot/1000:.2f} ms across {sum(cnt.values())} launches")
    print("-- Top-15 CUDA Kernels --")
    for name, dur in agg.most_common(15):
        pct = dur / max(tot, 1.0) * 100.0
        print(f"  {dur/1000:7.2f} ms ({pct:5.1f}%) | {cnt[name]:5d} calls | {dur/cnt[name]:7.1f} us/call | {name[:88]}")
    print("-- CUDA Runtime API Counts (counts alone do NOT prove graph coverage) --")
    for name, n in rt.most_common(10):
        print(f"  {n:6d}  {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()

    env_merged = dump_proc_environ()
    dump_log_truth(args.log or find_latest_log())
    if args.profile:
        run_bs1_profile(env_merged)


if __name__ == "__main__":
    main()
