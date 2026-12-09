#!/usr/bin/env python3
"""Controlled V11 A/B harness: fixed token IDs, /flush_cache, 3-run median, /get_server_info."""
import argparse
import concurrent.futures
import json
import os
import statistics
import time
import urllib.request

BASE = "http://127.0.0.1:30000"


def _admin_headers():
    key = os.environ.get("SGLANG_ADMIN_API_KEY", "").strip()
    if not key and os.path.isfile("/data/.sglang_admin_key"):
        key = open("/data/.sglang_admin_key").read().strip()
    return {"Authorization": f"Bearer {key}"} if key else {}



def post_json(path, data, timeout=300):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
        return json.loads(body) if body.strip() else {}


def get_json(path, timeout=30):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def flush_cache():
    req = urllib.request.Request(BASE + "/flush_cache", data=b"{}", headers={"Content-Type": "application/json", **_admin_headers()})
    with urllib.request.urlopen(req, timeout=30) as r:
        if r.status not in (200, 204):
            raise RuntimeError(f"/flush_cache status={r.status}")


def run_one(prompt_len: int, gen_len: int, stream: bool = False) -> dict:
    ids = [100 + (i % 5000) for i in range(prompt_len)]
    payload = {
        "input_ids": ids,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": gen_len, "ignore_eos": True},
        "stream": stream,
    }
    t0 = time.perf_counter()
    res = post_json("/generate", payload)
    wall = time.perf_counter() - t0
    meta = res.get("meta_info", {})
    comp = int(meta.get("completion_tokens", gen_len))
    e2e_l = float(meta.get("e2e_latency") or wall)
    return {"tokens": comp, "wall_s": e2e_l, "e2e_tps": comp / max(e2e_l, 1e-6)}


def bench_concurrency(c: int, prompt_len: int, gen_len: int) -> dict:
    flush_cache()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
        futs = [ex.submit(run_one, prompt_len, gen_len, False) for _ in range(c)]
        outs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_tok = sum(x["tokens"] for x in outs)
    return {"concurrency": c, "tot_tokens": tot_tok, "wall_s": round(wall, 4), "agg_tps": round(tot_tok / max(wall, 1e-6), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v11_ab")
    ap.add_argument("--concurrencies", default="1,4,8,16")
    ap.add_argument("--gen-tokens", type=int, default=256)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    info = get_json("/get_server_info")
    print(f"[AB] tag={args.tag} spec={info.get('speculative_algorithm')} radix={not info.get('disable_radix_cache', True)} det={info.get('enable_deterministic_inference')}")

    # Warmup
    flush_cache()
    run_one(128, 32)

    report = {"tag": args.tag, "server_info": info, "results": {}}
    for c in [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]:
        samples = [bench_concurrency(c, args.prompt_len, args.gen_tokens) for _ in range(args.runs)]
        med = statistics.median(s["agg_tps"] for s in samples)
        report["results"][f"C{c}"] = {"median_tps": round(med, 2), "samples": samples}
        print(f"  C{c:<2d}: median={med:8.2f} tok/s | runs={[s['agg_tps'] for s in samples]}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print("Saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
