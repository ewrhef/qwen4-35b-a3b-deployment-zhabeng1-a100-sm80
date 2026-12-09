#!/usr/bin/env python3
"""qwen4_bench.py - tokenizer-accurate single-stream / concurrency benchmark.

Usage:
  python3 qwen4_bench.py --base http://127.0.0.1:18080 --model qwen4-27b \
      --tokenizer /opt/models/qwen4-27b --tokens 20000 --max-tokens 128 --conc 1

Builds a prompt of exactly N tokens with the model's own tokenizer, sends a
greedy request, and reports TTFT / decode tok/s / aggregate tok/s. With --conc>1
it runs N workers with different random seeds (no prefix-cache cheating).
"""
import argparse, json, random, statistics, threading, time, urllib.request

def make_prompt(tok, n, seed):
    rng = random.Random(seed)
    words = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6)) for _ in range(8)]
    base = " ".join(words)
    reps = max(1, int(n / 8) + 16)
    ids = tok.encode(" ".join([base] * reps), add_special_tokens=False)
    return tok.decode(ids[:n], skip_special_tokens=False)

def one(base, model, prompt, max_tokens, timeout):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; n = 0; usage = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            try:
                d = json.loads(p)
            except Exception:
                continue
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    if ttft is None:
                        ttft = time.time() - t0
                    n += 1
    total = time.time() - t0
    ctok = (usage or {}).get("completion_tokens") or n
    decode = (ctok - 1) / max(1e-9, total - (ttft or 0)) if ctok > 1 else 0.0
    return {"ttft": ttft, "total": total, "ctok": ctok,
            "ptok": (usage or {}).get("prompt_tokens"), "decode": decode}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default="qwen4-27b")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tokens", type=int, default=20000)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    for r_i in range(args.rounds):
        barrier = threading.Barrier(args.conc)
        res = [None] * args.conc
        def work(i):
            p = make_prompt(tok, args.tokens, r_i * 1000 + i)
            barrier.wait()
            try:
                res[i] = one(args.base, args.model, p, args.max_tokens, args.timeout)
            except Exception as e:
                res[i] = {"error": repr(e)[:300]}
        ts = [threading.Thread(target=work, args=(i,)) for i in range(args.conc)]
        t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]; wall = time.time() - t0
        ok = [x for x in res if x and "error" not in x]
        bad = [x for x in res if x and "error" in x]
        out = {"label": args.label, "conc": args.conc, "round": r_i,
               "prompt_tokens": ok[0]["ptok"] if ok else None,
               "ttft_p50": round(statistics.median([x["ttft"] for x in ok]), 2) if ok else None,
               "decode_p50": round(statistics.median([x["decode"] for x in ok]), 1) if ok else None,
               "agg_tps": round(sum(x["ctok"] for x in ok) / wall, 1) if ok else None,
               "wall": round(wall, 2), "errors": len(bad)}
        print(json.dumps(out, ensure_ascii=False), flush=True)
        if bad:
            print(json.dumps({"first_error": bad[0]}, ensure_ascii=False), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
