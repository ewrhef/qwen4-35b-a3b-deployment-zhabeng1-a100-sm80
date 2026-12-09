#!/usr/bin/env python3
"""Consistent throughput / TTFT measurement. Same prompts, same method, any engine.

Used for the baseline (step 1) and for cross-model comparison (step 5). Emits JSON so
results from different models can be diffed mechanically instead of by eye.

  python3 bench.py --base http://127.0.0.1:8000 --model coder390 --runs 5
  python3 bench.py --base http://127.0.0.1:8000 --context-probe 524288 --json out.json
"""
import argparse, json, statistics, sys, time, urllib.request

PROMPTS = {
    "code": "写一个快速排序实现，带注释",
    "chat": "用一句话解释光速",
    "copy": "把下面这段原样重复一遍：自然算力计算机科技工作室",
}

def stream_gen(base, model, prompt, max_tokens, timeout):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, text, usage = None, [], None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            ch = (obj.get("choices") or [{}])[0]
            d = ch.get("delta") or {}
            if ttft is None and (d.get("content") or d.get("reasoning_content")):
                ttft = time.perf_counter() - t0
            if d.get("content"):
                text.append(d["content"])
            if obj.get("usage"):
                usage = obj["usage"]
    wall = time.perf_counter() - t0
    n = (usage or {}).get("completion_tokens") or len(text)
    return {"wall": wall, "ttft": ttft, "tokens": n,
            "tps": (n / wall if wall > 0 else 0.0), "chars": len("".join(text))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="coder390")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompt", default=None, help="pick one of: " + ",".join(PROMPTS))
    ap.add_argument("--context-probe", type=int, default=0,
                    help="also send a prompt of roughly N tokens to test long-context prefill")
    ap.add_argument("--json", default=None, help="write results to this file")
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()

    prompt = PROMPTS[a.prompt or "code"]
    print("target %s  model %s  max_tokens %d" % (a.base, a.model, a.max_tokens))
    stream_gen(a.base, a.model, "hi", 8, a.timeout)  # warm-up, discarded

    samples, ttfts = [], []
    for i in range(a.runs):
        r = stream_gen(a.base, a.model, prompt, a.max_tokens, a.timeout)
        samples.append(r)
        print("  run %d: %.2fs  %d tok  %.1f tok/s  ttft %.3fs"
              % (i + 1, r["wall"], r["tokens"], r["tps"], r["ttft"] or 0))
        if r["ttft"] is not None:
            ttfts.append(r["ttft"])

    tps = [s["tps"] for s in samples]
    out = {
        "base": a.base, "model": a.model, "prompt": a.prompt or "code",
        "max_tokens": a.max_tokens, "runs": a.runs,
        "tps_median": statistics.median(tps), "tps_min": min(tps), "tps_max": max(tps),
        "ttft_median": statistics.median(ttfts) if ttfts else None,
        "samples": samples,
    }

    print("")
    print("median %.1f tok/s (min %.1f max %.1f)  ttft %.3fs"
          % (out["tps_median"], out["tps_min"], out["tps_max"], out["ttft_median"] or 0))

    if a.context_probe:
        n = max(1, a.context_probe * 4)
        filler = ("abcdefghij" * (n // 10 + 1))[:n]
        print("long-context prefill probe: ~%d tokens, first run (cold)" % a.context_probe)
        t0 = time.perf_counter()
        r1 = stream_gen(a.base, a.model, filler + chr(10) + "只回复OK", 8, a.timeout)
        cold = time.perf_counter() - t0
        print("  cold prefill %.1fs  ttft %.1fs" % (cold, r1["ttft"] or 0))
        t0 = time.perf_counter()
        r2 = stream_gen(a.base, a.model, filler + chr(10) + "只回复OK", 8, a.timeout)
        warm = time.perf_counter() - t0
        print("  same prefix again %.2fs  ttft %.3fs (cache hit)" % (warm, r2["ttft"] or 0))
        out["context_probe"] = {"tokens": a.context_probe, "cold_s": cold,
                                "warm_s": warm, "warm_ttft": r2["ttft"]}

    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
        print("wrote", a.json)

if __name__ == "__main__":
    main()
