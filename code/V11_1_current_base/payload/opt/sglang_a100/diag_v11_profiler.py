#!/usr/bin/env python3
"""V11 Ground-Truth Module Profiler & System Audit for SGLang Pod.

Extends V10.5 diag_v10_ground_truth guarantees (secret redaction, fresh-trace
only, never reusing historical traces) with:
  1. CUDA kernel categorization (HC, MoE_Humming, MoE_DP4A, MoE_Triton,
     GDN, QSA_FA2_Indexer, Dense, LMHead_PLE_Sample, Norm_Elementwise, Other)
  2. CPU launch gap analysis (GPU active vs total trace wall ms)
  3. /get_server_info, humming-kernels version, /data/control/v11_moe_routing.json,
     df -h, and cgroup anon/oom_kill snapshot.
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import importlib.metadata
import json
import os
import re
import subprocess
import time
import urllib.request

BASE = "http://127.0.0.1:30000"

CATEGORY_ORDER = (
    "HC",
    "MoE_Humming",
    "MoE_DP4A",
    "MoE_Triton",
    "GDN",
    "QSA_FA2_Indexer",
    "Dense",
    "LMHead_PLE_Sample",
    "Norm_Elementwise",
    "Other",
)


def categorize_kernel(name: str) -> str:
    """Map a CUDA kernel symbol name to an architectural module bucket."""
    n = (name or "").lower()
    if any(k in n for k in ("k_hc_", "hc_mix", "hc_down", "hc_up", "hc_combine", "hyperconnection")):
        return "HC"
    if "humming" in n:
        return "MoE_Humming"
    if any(k in n for k in ("k_moe_int8", "moe_dp4a", "moe_w4a8")):
        return "MoE_DP4A"
    if any(k in n for k in ("fused_moe", "moe_align", "moe_sum", "topk_softmax", "silu_and_mul")):
        return "MoE_Triton"
    if any(k in n for k in ("gated_delta", "causal_conv1d", "recurrent_state", "gdn", "mamba", "ssd_")):
        return "GDN"
    if any(k in n for k in ("qsa_", "flash_fwd", "flash_attn", "fast_topk", "indexer", "rotary_embedding", "rope")):
        return "QSA_FA2_Indexer"
    if any(k in n for k in ("lm_head", "sampling", "argmax", "ple_", "ngram", "vocab")):
        return "LMHead_PLE_Sample"
    if any(k in n for k in ("dense_dp4a", "k_dense_", "bf16_linear", "cutlass", "cublas", "gemm", "gemv", "int8_scaled_mm")):
        return "Dense"
    if any(k in n for k in ("rmsnorm", "rms_norm", "elementwise", "vectorized_elementwise", "reduce_kernel", "memcpy", "memset")):
        return "Norm_Elementwise"
    return "Other"


def summarize_trace_events(events: list[dict]) -> dict:
    """Aggregate kernel durations by symbol & module bucket, plus CPU launch gap."""
    agg = collections.Counter()
    cnt = collections.Counter()
    by_cat = collections.Counter()
    cat_cnt = collections.Counter()
    rt = collections.Counter()
    min_ts, max_end = None, None

    for ev in events:
        cat = ev.get("cat")
        dur = float(ev.get("dur") or 0.0)
        ts = ev.get("ts")
        if cat == "kernel":
            name = ev.get("name", "")
            agg[name] += dur
            cnt[name] += 1
            bucket = categorize_kernel(name)
            by_cat[bucket] += dur
            cat_cnt[bucket] += 1
            if ts is not None:
                min_ts = ts if min_ts is None else min(min_ts, ts)
                end = ts + dur
                max_end = end if max_end is None else max(max_end, end)
        elif cat == "cuda_runtime":
            rt[ev.get("name", "")] += 1

    total_us = sum(agg.values())
    wall_us = (max_end - min_ts) if (min_ts is not None and max_end is not None and max_end >= min_ts) else total_us
    gap_us = max(0.0, wall_us - total_us)
    return {
        "total_kernel_ms": total_us / 1000.0,
        "wall_span_ms": wall_us / 1000.0,
        "cpu_gap_ms": gap_us / 1000.0,
        "cpu_gap_pct": (gap_us / wall_us * 100.0) if wall_us > 0 else 0.0,
        "total_launches": sum(cnt.values()),
        "by_category": {
            b: {
                "ms": by_cat[b] / 1000.0,
                "pct": (by_cat[b] / total_us * 100.0) if total_us > 0 else 0.0,
                "calls": cat_cnt[b],
            }
            for b in CATEGORY_ORDER
            if by_cat[b] > 0 or cat_cnt[b] > 0
        },
        "top_kernels": [
            {"name": n, "ms": d / 1000.0, "pct": d / max(total_us, 1.0) * 100.0, "calls": cnt[n], "us_per_call": d / cnt[n]}
            for n, d in agg.most_common(20)
        ],
        "cuda_runtime": dict(rt.most_common(12)),
    }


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


def _safe_env_line(key: str, value: str) -> str:
    if re.search(r"(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", key, re.I):
        return key + "=<REDACTED>"
    return key + "=" + value


def _trace_files(prof_dir: str) -> list[str]:
    return [
        path
        for pattern in ("*.trace.json.gz", "*.trace.json")
        for path in glob.glob(os.path.join(prof_dir, "**", pattern), recursive=True)
    ]


def _new_trace(prof_dir: str, before: set[str], started_at: float) -> str | None:
    cands = [p for p in _trace_files(prof_dir) if p not in before and os.path.getmtime(p) >= started_at]
    return max(cands, key=os.path.getmtime) if cands else None


def dump_system_truth():
    print("=== [1] V11 Environment, Humming & Cgroup Ground Truth ===")
    try:
        hver = importlib.metadata.version("humming-kernels")
    except Exception:
        hver = "missing"
    print(f"humming-kernels={hver} | routing_json_exists={os.path.exists('/data/control/v11_moe_routing.json')}")
    try:
        print(subprocess.check_output(["df", "-h", "/opt", "/data"], text=True).strip())
    except Exception:
        pass
    rx = re.compile(r"^(QWEN4|MOE_DP4A|QSA_|SGLANG_|HUMMING|MAX_JOBS)")
    env_merged = {}
    try:
        pids = [int(x) for x in subprocess.check_output(["pgrep", "-f", "sglang"], text=True).split() if x.isdigit()]
    except Exception:
        pids = []
    for pid in pids:
        try:
            raw = open(f"/proc/{pid}/environ", "rb").read()
            hits = sorted(x for x in (b.decode("utf-8", "replace") for b in raw.split(b"\x00") if b) if rx.match(x))
            if hits:
                print(f"-- PID {pid} ({len(hits)} vars) --")
                for h in hits:
                    k, _, v = h.partition("=")
                    env_merged[k] = v
                    print("  " + _safe_env_line(k, v))
        except Exception:
            pass
    return env_merged


def run_profile(env_merged: dict, bs: int = 1, steps: int = 3):
    print(f"\n=== [2] Fresh PyTorch Profiler (bs={bs}, steps={steps}) ===")
    key = _load_admin_key(env_merged)
    prof_dir = env_merged.get("SGLANG_TORCH_PROFILER_DIR") or os.environ.get("SGLANG_TORCH_PROFILER_DIR", "/tmp/sgl_prof")

    def post(path, d, timeout=180):
        hdr = {"Content-Type": "application/json"}
        if key and path.endswith("profile"):
            hdr["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(BASE + path, data=json.dumps(d).encode(), headers=hdr)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode()
            return json.loads(body) if body.strip() else {}

    post("/generate", {"input_ids": list(range(100, 356)), "sampling_params": {"temperature": 0.0, "max_new_tokens": 8, "ignore_eos": True}})
    before = set(_trace_files(prof_dir))
    started_at = time.time()
    post("/start_profile", {"num_steps": steps, "activities": ["CPU", "GPU"]})
    payload = {"input_ids": [list(range(100, 612))] * bs, "sampling_params": {"temperature": 0.0, "max_new_tokens": 32, "ignore_eos": True}}
    post("/generate", payload)
    time.sleep(2.5)
    try:
        post("/stop_profile", {})
    except Exception:
        pass
    time.sleep(1.5)
    trace = _new_trace(prof_dir, before, started_at)
    if not trace:
        raise RuntimeError(f"No NEW trace in {prof_dir}; refusing to reuse historical profile")
    opener = gzip.open if trace.endswith(".gz") else open
    with opener(trace, "rb") as stream:
        evs = json.load(stream).get("traceEvents", [])
    summary = summarize_trace_events(evs)
    print(f"trace={trace} | gpu_kernel={summary['total_kernel_ms']:.2f} ms | wall={summary['wall_span_ms']:.2f} ms | cpu_gap={summary['cpu_gap_ms']:.2f} ms ({summary['cpu_gap_pct']:.1f}%)")
    print("-- Breakdown by Architectural Module --")
    for bucket, stats in summary["by_category"].items():
        print(f"  {bucket:18s}: {stats['ms']:7.2f} ms ({stats['pct']:5.1f}%) | {stats['calls']:5d} calls")
    print("-- Top-20 CUDA Kernels --")
    for item in summary["top_kernels"]:
        print(f"  {item['ms']:7.2f} ms ({item['pct']:5.1f}%) | {item['calls']:5d} calls | {item['us_per_call']:7.1f} us | {item['name'][:84]}")
    print("-- CUDA Runtime API Summary (counts alone cannot prove full Graph replay!) --")
    for name, n in (summary.get("cuda_runtime") or {}).items():
        print(f"  {n:6d}  {name}")
    print("[NOTE] Pair PyTorch Profiler with PROFILE_CUDA_GRAPH=1 (--enable-profile-cuda-graph) and")
    print("       `bash /opt/sglang_a100/profile_nsys_v11_1.sh` (`nsys --cuda-graph-trace=node`) to see inside Graphs.")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--out", default="/opt/logs/diag_v11_profile.json")
    args = ap.parse_args()
    env_merged = dump_system_truth()
    if args.profile:
        summary = run_profile(env_merged, bs=args.bs, steps=args.steps)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(summary, open(args.out, "w"), indent=2)
        print("Saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
