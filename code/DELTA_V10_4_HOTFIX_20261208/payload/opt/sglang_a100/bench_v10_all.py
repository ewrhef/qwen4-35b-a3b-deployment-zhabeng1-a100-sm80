#!/usr/bin/env python3
"""Unified single-configuration V10 benchmark suite.

Covers:
  - Warmup + A1/A2 single-stream (synthetic 512 + real Chinese + real code, 3-run median)
  - Concurrency scaling (C4, C8, C16, C24, C32, C48 — 3-run median)
  - 7-point warm Prefill (1K, 4K, 8K, 32K, 90K, 176K, 1,000,000)
  - Dual-denominator 8K MFU (vs 510.3 TFLOPS harmonic & vs 624 TOPS INT8) + power (W)
  - Effective decode HBM bandwidth & cgroup anon/oom_kill snapshot
"""
import argparse
import concurrent.futures
import json
import os
import random
import statistics
import subprocess
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:30000"


def post(path, payload, timeout=3600):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode()
    return json.loads(body), time.perf_counter() - t0


def flush():
    req = urllib.request.Request(BASE + "/flush_cache", data=b"{}", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        if r.status != 200:
            raise RuntimeError(f"/flush_cache returned HTTP {r.status}")


def get_server_info():
    req = urllib.request.Request(BASE + "/get_server_info", method="GET")
    with urllib.request.urlopen(req, timeout=30) as r:
        if r.status != 200:
            raise RuntimeError(f"/get_server_info returned HTTP {r.status}")
        info = json.loads(r.read().decode())
    sa = info.get("server_args") if isinstance(info.get("server_args"), dict) else info
    return {
        "speculative_algorithm": sa.get("speculative_algorithm") or info.get("speculative_algorithm"),
        "speculative_num_steps": sa.get("speculative_num_steps") or info.get("speculative_num_steps"),
        "speculative_num_draft_tokens": sa.get("speculative_num_draft_tokens") or info.get("speculative_num_draft_tokens"),
        "kv_cache_dtype": sa.get("kv_cache_dtype") or info.get("kv_cache_dtype"),
        "max_total_num_tokens": info.get("max_total_num_tokens") or sa.get("max_total_tokens"),
    }


def _extract_ttft(meta: dict):
    for k in ("first_token_latency", "time_to_first_token", "ttft", "prefill_latency"):
        v = meta.get(k)
        if v is not None:
            fv = float(v)
            if fv > 0.0:
                return fv
    return None


def gen_one(payload, timeout=900, post_fn=None):
    fn = post_fn or post
    d, wall = fn("/generate", payload, timeout=timeout)
    meta = d.get("meta_info", {})
    e2e = float(meta.get("e2e_latency") or wall)
    ttft = _extract_ttft(meta)
    comp = int(meta.get("completion_tokens") or 0)
    tps_e2e = comp / max(e2e, 1e-4)
    tps_decode = None
    if ttft is not None and e2e > ttft and comp > 1:
        tps_decode = (comp - 1) / max(e2e - ttft, 1e-4)
    return {
        "wall": wall,
        "e2e": e2e,
        "ttft": ttft,
        "ttft_available": ttft is not None,
        "comp": comp,
        "tps_decode": tps_decode,
        "tps_e2e": tps_e2e,
        "accept_len": meta.get("spec_accept_length"),
        "accept_rate": meta.get("spec_accept_rate"),
    }


class PowerMonitor:
    """Background 0.5s nvidia-smi sampler for steady-state & peak GPU power."""

    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples_w = []
        self.sm_clocks = []
        self._stop = threading.Event()
        self._th = None

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw,clocks.sm", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=2,
                ).strip()
                if out:
                    p_str, c_str = [x.strip() for x in out.splitlines()[0].split(",")[:2]]
                    self.samples_w.append(float(p_str))
                    self.sm_clocks.append(int(float(c_str)))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._th = threading.Thread(target=self._poll, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=2)

    def summary(self):
        if not self.samples_w:
            return {"samples": 0, "steady_median_w": None, "peak_w": None, "sm_clock_mhz": None}
        return {
            "samples": len(self.samples_w),
            "steady_median_w": round(statistics.median(self.samples_w), 1),
            "peak_w": round(max(self.samples_w), 1),
            "sm_clock_mhz": statistics.median(self.sm_clocks) if self.sm_clocks else None,
        }


def median_run(label, fn, reps=3):
    runs = []
    for _ in range(reps):
        runs.append(fn())
    dec_vals = [x["tps_decode"] for x in runs if x.get("tps_decode") is not None]
    e2e_vals = [x["tps_e2e"] for x in runs if x.get("tps_e2e") is not None]
    med_dec = statistics.median(dec_vals) if len(dec_vals) == len(runs) and dec_vals else None
    med_e2e = statistics.median(e2e_vals) if e2e_vals else None
    accs = [x["accept_len"] for x in runs if x.get("accept_len") is not None]
    acc_med = statistics.median(accs) if accs else None
    dec_str = f"{med_dec:.1f}" if med_dec is not None else "N/A(no_ttft)"
    e2e_str = f"{med_e2e:.1f}" if med_e2e is not None else "N/A"
    print(
        f"  [{label}] decode_med={dec_str} t/s | e2e_med={e2e_str} t/s "
        f"(ttft_ok={len(dec_vals)}/{len(runs)}, accept_len={round(acc_med, 2) if acc_med else None})",
        flush=True,
    )
    return {
        "median_decode_tps": round(med_dec, 2) if med_dec is not None else None,
        "median_tps": round(med_dec, 2) if med_dec is not None else None,
        "median_e2e_tps": round(med_e2e, 2) if med_e2e is not None else None,
        "ttft_available_count": f"{len(dec_vals)}/{len(runs)}",
        "median_accept_len": round(acc_med, 3) if acc_med else None,
        "runs": runs,
    }


def run_concurrent(c, max_tok=256):
    def one(idx):
        return gen_one({
            "input_ids": list(range(1000 + idx * 7, 1064 + idx * 7)),
            "sampling_params": {"temperature": 0.0, "max_new_tokens": max_tok, "ignore_eos": True},
        })
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
        res = list(ex.map(one, range(c)))
    wall = time.perf_counter() - t0
    tot_tok = sum(x["comp"] for x in res)
    ttfts = [x["ttft"] for x in res if x["ttft"] is not None]
    wall_tps = tot_tok / max(wall, 1e-3)
    agg_decode_tps = (tot_tok / max(wall - min(ttfts), 1e-3)) if len(ttfts) == len(res) else None
    accs = [x["accept_len"] for x in res if x.get("accept_len") is not None]
    return {
        "c": c,
        "tps_decode": agg_decode_tps,
        "tps_e2e": wall_tps,
        "wall_tps": wall_tps,
        "wall": wall,
        "tot_tok": tot_tok,
        "max_ttft": max(ttfts) if ttfts else None,
        "accept_len": statistics.mean(accs) if accs else None,
    }


def make_ids(n):
    os.makedirs("/tmp/prefill_ids", exist_ok=True)
    fp = f"/tmp/prefill_ids/ids_{n}.json"
    if os.path.exists(fp):
        return json.load(open(fp))
    random.seed(1234 + n)
    ids = [random.randint(1000, 120000) for _ in range(n)]
    json.dump(ids, open(fp, "w"))
    return ids


def run_prefill(n):
    ids = make_ids(n)
    res = gen_one({"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}}, timeout=3600)
    tps = n / max(res["e2e"], 1e-4)
    print(f"  [Prefill {n:7d}] e2e={res['e2e']:.3f}s -> {tps:,.1f} tok/s", flush=True)
    return {"tokens": n, "e2e_s": round(res["e2e"], 4), "tps": round(tps, 2)}


def sample_power_and_mem():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,power.draw,clocks.sm,clocks.mem", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    anon = oom = "?"
    try:
        for ln in open("/sys/fs/cgroup/memory.stat"):
            if ln.startswith("anon "):
                anon = str(round(int(ln.split()[1]) / 2**30, 2)) + " GiB"
        for ln in open("/sys/fs/cgroup/memory.events"):
            if ln.startswith("oom_kill "):
                oom = ln.split()[1]
    except Exception:
        pass
    return {"gpu_csv": out, "anon": anon, "oom_kill": oom}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrencies", default="4,8,16,32")
    ap.add_argument("--prefill", default="1024,4096,8192,32768,90000,176000,1000000")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="/opt/logs/bench_v10_all.json")
    args = ap.parse_args()

    sinfo = get_server_info()
    print("[SERVER_INFO]", sinfo, flush=True)
    print("=== [0] Warmup (1x short + 1x 8K) ===")
    gen_one({"input_ids": list(range(100, 612)), "sampling_params": {"temperature": 0.0, "max_new_tokens": 64, "ignore_eos": True}})
    gen_one({"input_ids": make_ids(8192), "sampling_params": {"temperature": 0.0, "max_new_tokens": 1}})
    flush()

    report = {"server_info": sinfo, "sys_before": sample_power_and_mem()}

    print("\n=== [1] Single-stream Decode (Synthetic 512 + Real Chinese + Real Code) ===")
    with PowerMonitor() as pm_dec:
        report["bs1_synth"] = median_run(
            "BS1_SYNTH",
            lambda: gen_one({"input_ids": list(range(100, 612)), "sampling_params": {"temperature": 0.0, "max_new_tokens": 512, "ignore_eos": True}}),
            args.reps,
        )
        zh_prompt = "请系统详细阐述高性能大模型推理引擎在 Ampere A100 架构下如何通过 KV Cache 压缩、投机采样与算子融合突破显存带宽瓶颈，给出数学推导和工程实践细节。"
        code_prompt = "Write a complete, production-grade C++20 lock-free MPMC ring buffer with cache-line padding, memory orderings, unit tests, and detailed comments."
        report["bs1_real_zh"] = median_run(
            "BS1_REAL_ZH",
            lambda: gen_one({"text": zh_prompt, "sampling_params": {"temperature": 0.0, "max_new_tokens": 512, "ignore_eos": True}}),
            args.reps,
        )
        report["bs1_real_code"] = median_run(
            "BS1_REAL_CODE",
            lambda: gen_one({"text": code_prompt, "sampling_params": {"temperature": 0.0, "max_new_tokens": 512, "ignore_eos": True}}),
            args.reps,
        )
    report["power_decode"] = pm_dec.summary()
    print("  [POWER decode]", report["power_decode"], flush=True)

    print("\n=== [2] Concurrency Scaling ===")
    report["concurrency"] = {}
    with PowerMonitor() as pm_conc:
        for cs in args.concurrencies.split(","):
            c = int(cs.strip())
            report["concurrency"][f"C{c}"] = median_run(f"C{c}", lambda c=c: run_concurrent(c, 256), args.reps)
    report["power_concurrency"] = pm_conc.summary()
    print("  [POWER concurrency]", report["power_concurrency"], flush=True)

    print("\n=== [3] 7-Point Warm Prefill Curve ===")
    report["prefill"] = []
    for ps in args.prefill.split(","):
        p = int(ps.strip())
        if p == 8192:
            with PowerMonitor() as pm_8k:
                report["prefill"].append(run_prefill(p))
            report["power_prefill_8k"] = pm_8k.summary()
            tps8 = report["prefill"][-1]["tps"]
            tflops_real = tps8 * 8.688 / 1000.0
            report["mfu_8k"] = {
                "sustained_tflops": round(tflops_real, 2),
                "mfu_vs_510_3_harmonic_pct": round(tflops_real / 510.3 * 100, 2),
                "mfu_vs_624_int8_pct": round(tflops_real / 624.0 * 100, 2),
            }
            print(f"    -> 8K MFU: {tflops_real:.1f} TFLOPS | {report['mfu_8k']['mfu_vs_510_3_harmonic_pct']}% (vs 510.3T) | {report['mfu_8k']['mfu_vs_624_int8_pct']}% (vs 624T) | power={report['power_prefill_8k']}")
        else:
            report["prefill"].append(run_prefill(p))

    report["sys_after"] = sample_power_and_mem()
    json.dump(report, open(args.out, "w"), indent=2, ensure_ascii=False)
    print("\nSAVED:", args.out)
    print("SYS:", report["sys_after"])


if __name__ == "__main__":
    main()
