#!/usr/bin/env python3
"""Benchmark harness for the A100 Qwen4 deployment (SGLang or Strata, OpenAI API).

Measures, with one JSON output file:
  * cold prefill tok/s   - a unique random salt per request defeats the radix/prefix cache,
                           so `prompt_tokens / (ttft - net_overhead)` is real prefill work
  * decode tok/s         - stream=true, effort off, measured from first token to last token
  * concurrency          - N parallel streams, aggregate completion tok/s
  * power / clocks       - nvidia-smi sampled while the load runs (pod only)

Usage:
  python measure.py --base http://127.0.0.1:30000 --model qwen4 --tag sglang_loop3
  python measure.py --base http://127.0.0.1:30000 --model qwen4 --prefill 8192 90000 \
                    --decode 512 --conc 4 16 --tag capstone
Options:
  --tok-per-char 0.42   fallback prompt-token estimate when the server has no tokenizer
                        (only used for the log line; usage.prompt_tokens wins when present)
"""
import argparse
import concurrent.futures as cf
import json
import random
import string
import subprocess
import threading
import time
import urllib.request


def _post(url, payload, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def _salt(n=24):
    return "".join(random.choice(string.ascii_letters + string.digits) for _ in range(n))


def _filler(words, seed):
    rng = random.Random(seed)
    vocab = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron "
             "pi rho sigma tau upsilon phi chi psi omega kernel tensor memory cache vector "
             "matrix gradient token stream buffer latency throughput pipeline").split()
    return " ".join(rng.choice(vocab) for _ in range(words))


def make_prompt(target_tokens, tok_per_word=1.34, salt=None):
    """Deterministic filler with a unique salt prefix (defeats prefix caching)."""
    words = max(8, int(target_tokens / tok_per_word))
    head = f"[salt {salt or _salt()}]"
    body = _filler(words, salt or random.random())
    q = f"\n\nQuestion: reply with the single word OK and nothing else.\n"
    return head + " " + body + q


def stream_chat(base, model, prompt, max_tokens, effort="none", timeout=1800):
    """Return dict: ttft, first_content, last_t, n_frames, text, usage_prompt_tokens, wall."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": effort not in ("off", "none")},
    }
    t0 = time.time()
    ttft = None
    last = None
    n = 0
    out = []
    usage_prompt = None
    completion = None
    with _post(base + "/v1/chat/completions", payload, timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            now = time.time()
            u = obj.get("usage") or {}
            if u.get("prompt_tokens"):
                usage_prompt = u["prompt_tokens"]
            if u.get("completion_tokens"):
                completion = u["completion_tokens"]
            ch = (obj.get("choices") or [{}])[0]
            d = ch.get("delta") or {}
            piece = d.get("content") or ""
            reasoning = d.get("reasoning_content") or ""
            if (piece or reasoning) and ttft is None:
                ttft = now - t0
            if piece or reasoning:
                n += 1
                last = now - t0
            if piece:
                out.append(piece)
        wall = time.time() - t0
    return {"ttft": ttft or wall, "last": last or wall, "frames": n, "text": "".join(out)[:400],
            "prompt_tokens": usage_prompt, "completion_tokens": completion, "wall": wall}


class PowerSampler(threading.Thread):
    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval, self.samples, self._stop = interval, [], threading.Event()

    def run(self):
        q = ["nvidia-smi", "--query-gpu=power.draw,clocks.sm,utilization.gpu,memory.used,"
                            "memory.total", "--format=csv,noheader,nounits"]
        while not self._stop.is_set():
            try:
                out = subprocess.run(q, capture_output=True, text=True, timeout=4).stdout.strip()
                if out:
                    p, clk, util, used, tot = [x.strip() for x in out.split(",")]
                    self.samples.append({"w": float(p), "sm": int(clk), "util": int(util),
                                         "gpu_mib": int(used), "total_mib": int(tot)})
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        self.join(timeout=5)
        if not self.samples:
            return {}
        n = len(self.samples)
        return {"w_mean": round(sum(s["w"] for s in self.samples) / n, 1),
                "w_max": max(s["w"] for s in self.samples),
                "sm_mean": round(sum(s["sm"] for s in self.samples) / n),
                "util_mean": round(sum(s["util"] for s in self.samples) / n, 1),
                "gpu_mib_max": max(s["gpu_mib"] for s in self.samples),
                "total_mib": self.samples[0]["total_mib"]}


def run_prefill(base, model, target, reps, effort):
    res = []
    for _ in range(reps):
        p = make_prompt(target)
        r = stream_chat(base, model, p, 8, effort)
        pt = r["prompt_tokens"] or int(len(p) * 0.42)
        tps = pt / max(r["ttft"], 1e-6)
        res.append({"target": target, "prompt_tokens": pt, "ttft": round(r["ttft"], 3),
                    "prefill_tok_s": round(tps, 1), "frames": r["frames"]})
        print(f"  prefill target={target} prompt={pt} ttft={r['ttft']:.2f}s "
              f"-> {tps:,.0f} tok/s", flush=True)
    return res


def run_decode(base, model, prompt, max_tokens, reps, effort):
    res = []
    for _ in range(reps):
        r = stream_chat(base, model, prompt, max_tokens, effort)
        gen = r["completion_tokens"] or r["frames"]
        dt = max(r["last"] - r["ttft"], 1e-6)
        tps = gen / dt
        res.append({"completion_tokens": gen, "ttft": round(r["ttft"], 3),
                    "decode_tok_s": round(tps, 1), "wall": round(r["wall"], 2),
                    "text": r["text"][:80]})
        print(f"  decode max={max_tokens} gen={gen} ttft={r['ttft']:.2f}s "
              f"decode={tps:.1f} tok/s  text={r['text'][:40]!r}", flush=True)
    return res


def run_conc(base, model, n, prompt_tokens, max_tokens, effort):
    prompts = [make_prompt(prompt_tokens) for _ in range(n)]
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(stream_chat, base, model, p, max_tokens, effort) for p in prompts]
        outs = [f.result() for f in futs]
    wall = time.time() - t0
    gen = sum((o["completion_tokens"] or o["frames"]) for o in outs)
    agg = gen / wall
    per = [round((o["completion_tokens"] or o["frames"]) /
                 max(o["last"] - o["ttft"], 1e-6), 1) for o in outs]
    row = {"n": n, "prompt_tokens": prompt_tokens, "max_tokens": max_tokens,
           "wall": round(wall, 2), "total_completion": gen, "agg_tok_s": round(agg, 1),
           "per_stream_tok_s": per,
           "ttft": [round(o["ttft"], 2) for o in outs],
           "empty": sum(1 for o in outs if not o["text"].strip())}
    print(f"  conc n={n} prompt={prompt_tokens} wall={wall:.2f}s total={gen} "
          f"-> agg {agg:.1f} tok/s per={per}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--prefill", type=int, nargs="*", default=[1000, 8192, 90000])
    ap.add_argument("--prefill-reps", type=int, default=1)
    ap.add_argument("--decode", type=int, default=512)
    ap.add_argument("--decode-reps", type=int, default=2)
    ap.add_argument("--decode-ctx", type=int, default=8192,
                    help="prompt size used as decode context")
    ap.add_argument("--conc", type=int, nargs="*", default=[4, 16])
    ap.add_argument("--conc-prompt", type=int, default=8192)
    ap.add_argument("--conc-tokens", type=int, default=256)
    ap.add_argument("--effort", default="none")
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--skip-decode", action="store_true")
    ap.add_argument("--skip-conc", action="store_true")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    print(f"== {args.tag} base={base} model={args.model} effort={args.effort}", flush=True)
    ps = PowerSampler()
    ps.start()
    report = {"tag": args.tag, "base": base, "model": args.model, "ts": time.time(),
              "prefill": [], "decode": [], "conc": []}
    try:
        if not args.skip_prefill:
            print("-- prefill (cold, unique salt) --", flush=True)
            for t in args.prefill:
                report["prefill"] += run_prefill(base, args.model, t, args.prefill_reps, args.effort)
        if not args.skip_decode:
            print("-- decode --", flush=True)
            p = make_prompt(args.decode_ctx)
            report["decode"] = run_decode(base, args.model, p, args.decode,
                                          args.decode_reps, args.effort)
        if not args.skip_conc:
            print("-- concurrency --", flush=True)
            for n in args.conc:
                report["conc"].append(run_conc(base, args.model, n, args.conc_prompt,
                                               args.conc_tokens, args.effort))
    finally:
        report["power"] = ps.stop()
        out = args.out or f"/data/logs/measure_{args.tag}.json"
        try:
            json.dump(report, open(out, "w"), indent=2)
            print(f"\nsaved {out}")
        except OSError as e:
            print(f"could not save {out}: {e}")
        print(json.dumps(report.get("power", {})))


if __name__ == "__main__":
    main()
