#!/usr/bin/env python3
"""Exact-length prompt bench for Coder390 (tokenizer-accurate)."""
import argparse, json, random, statistics, threading, time, urllib.request
from transformers import AutoTokenizer

TOK = "/opt/models/coder390/INT8/W8A8"

def make_prompt(tok, n_tokens, seed):
    rng = random.Random(seed)
    words = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6)) for _ in range(8)]
    base = " ".join(words)
    # grow text until id length >= n_tokens
    reps = max(1, int(n_tokens / 8) + 8)
    text = (" ".join([base] * reps))
    ids = tok.encode(text, add_special_tokens=False)
    return tok.decode(ids[:n_tokens], skip_special_tokens=False)

def one(base, model, prompt, max_tokens, temperature=0.0):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; n = 0; usage = None
    with urllib.request.urlopen(req, timeout=7200) as r:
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
                if delta.get("content") or delta.get("reasoning_content"):
                    if ttft is None:
                        ttft = time.time() - t0
                    n += 1
    total = time.time() - t0
    ctok = (usage or {}).get("completion_tokens") or n
    return {"ttft": ttft, "total": total, "ctok": ctok,
            "ptok": (usage or {}).get("prompt_tokens"), "decode": (ctok - 1) / max(1e-9, total - (ttft or 0)) if ctok > 1 else 0}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="skystar-67-helium")
    ap.add_argument("--tokens", type=int, default=30000)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TOK, trust_remote_code=True)
    for r_i in range(a.rounds):
        barrier = threading.Barrier(a.conc); res = [None] * a.conc
        def w(i):
            p = make_prompt(tok, a.tokens, r_i * 1000 + i)   # different prefix => no cache hit
            barrier.wait()
            try:
                res[i] = one(a.base, a.model, p, a.max_tokens)
            except Exception as e:
                res[i] = {"error": repr(e)[:300]}
        ts = [threading.Thread(target=w, args=(i,)) for i in range(a.conc)]
        t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]; wall = time.time() - t0
        ok = [x for x in res if x and "error" not in x]; bad = [x for x in res if x and "error" in x]
        out = {"label": a.label, "conc": a.conc, "round": r_i,
               "prompt_tokens": ok[0]["ptok"] if ok else None,
               "ttft_p50": round(statistics.median([x["ttft"] for x in ok]), 2) if ok else None,
               "ttft_max": round(max(x["ttft"] for x in ok), 2) if ok else None,
               "decode_p50": round(statistics.median([x["decode"] for x in ok]), 1) if ok else None,
               "agg_tps": round(sum(x["ctok"] for x in ok) / wall, 1) if ok else None,
               "wall": round(wall, 2), "errors": len(bad)}
        print(json.dumps(out, ensure_ascii=False), flush=True)
        if bad: print(json.dumps({"err": bad[0]}, ensure_ascii=False), flush=True)

main()
