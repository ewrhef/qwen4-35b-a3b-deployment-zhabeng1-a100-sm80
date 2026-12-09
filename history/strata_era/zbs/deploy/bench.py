#!/usr/bin/env python3
"""Coder390 bench: TTFT / decode tok/s, single + concurrent."""
import argparse, json, random, statistics, sys, threading, time, urllib.request

def post(base, path, body, timeout=1800):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def build_prompt(n_tokens, rnd):
    # ~3.2 chars/token for English code text; use random words to defeat prefix cache
    words = ["".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6)) for _ in range(n_tokens)]
    return " ".join(words)

def one_run(base, model, prompt, max_tokens, temperature=0.0, extra=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if extra:
        body.update(extra)
    t0 = time.time()
    ttft = None
    text_chars = 0
    usage = None
    with post(base, "/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except Exception:
                continue
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                rc = (ch.get("delta") or {}).get("reasoning_content") or ""
                if piece or rc:
                    if ttft is None:
                        ttft = time.time() - t0
                    text_chars += len(piece) + len(rc)
    total = time.time() - t0
    ctok = (usage or {}).get("completion_tokens") or 0
    ptok = (usage or {}).get("prompt_tokens") or 0
    decode = (ctok - 1) / (total - ttft) if (ttft and total > ttft and ctok > 1) else 0.0
    return {"ttft": ttft, "total": total, "completion_tokens": ctok,
            "prompt_tokens": ptok, "decode_tps": decode, "chars": text_chars}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="skystar-67-helium")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    results = []
    for r_i in range(args.rounds):
        prompt = build_prompt(args.prompt_tokens, random)
        barrier = threading.Barrier(args.conc)
        out = [None] * args.conc
        def worker(i):
            p = prompt if args.conc == 1 else build_prompt(args.prompt_tokens, random)
            barrier.wait()
            try:
                out[i] = one_run(args.base, args.model, p, args.max_tokens)
            except Exception as e:
                out[i] = {"error": repr(e)[:200]}
        ts = [threading.Thread(target=worker, args=(i,)) for i in range(args.conc)]
        t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]
        wall = time.time() - t0
        ok = [o for o in out if o and "error" not in o]
        errs = [o for o in out if o and "error" in o]
        agg = sum(o["completion_tokens"] for o in ok)
        line = {
            "label": args.label, "round": r_i, "conc": args.conc,
            "prompt_tokens": statistics.median([o["prompt_tokens"] for o in ok]) if ok else 0,
            "ttft_p50": round(statistics.median([o["ttft"] for o in ok]), 3) if ok else None,
            "ttft_p90": round(sorted([o["ttft"] for o in ok])[int(len(ok) * 0.9) - 1], 3) if len(ok) > 1 else (round(ok[0]["ttft"], 3) if ok else None),
            "decode_tps_p50": round(statistics.median([o["decode_tps"] for o in ok]), 1) if ok else None,
            "agg_tps": round(agg / wall, 1) if wall else None,
            "completion_tokens": agg, "wall": round(wall, 2),
            "errors": len(errs),
        }
        print(json.dumps(line, ensure_ascii=False), flush=True)
        if errs:
            print(json.dumps({"sample_error": errs[0]}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
