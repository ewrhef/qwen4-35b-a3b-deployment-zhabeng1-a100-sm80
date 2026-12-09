#!/usr/bin/env python3
"""2026-12-06 Loop3 single-instance benchmark: cold prefill / TTFT / decode, direct 8080 + qapi client path."""
import json, time, urllib.request, random, string, sys, re, os

ENGINE = "http://127.0.0.1:8080/v1/chat/completions"
QAPI = "http://127.0.0.1:18080/v1/chat/completions"
MODEL = "qwen4-35b-a3b-ud-q4_k_xl"
LOG = "/data/logs/engine_child.log"

def mkfill(n_tokens):
    # ~1.6 chars/token for zh; use distinct prefix each call so prefix cache misses
    tag = "".join(random.choice(string.ascii_lowercase) for _ in range(12))
    base = (f"[run-{tag}] 这是一段用于预填测量的技术说明，讨论混合专家模型的显存带宽、专家路由、"
            "投机解码与长上下文注意力。每句话都包含独立的信息点，避免重复。")
    s = base
    while len(s) < n_tokens * 1.7:
        s += base
    return s

def logsize():
    try: return os.path.getsize(LOG)
    except OSError: return 0

def newlines(off):
    try:
        with open(LOG, "rb") as f:
            f.seek(off); data = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return data

def req(url, body, timeout, stream=False):
    r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=timeout) as x:
        if stream:
            first = None; content = ""; frames = 0
            for raw in x:
                frames += 1
                line = raw.decode("utf-8", "replace")
                if not line.startswith("data: "): continue
                d = line[6:].strip()
                if d == "[DONE]": break
                try: o = json.loads(d)
                except Exception: continue
                de = (o.get("choices") or [{}])[0].get("delta") or {}
                if first is None and (de.get("content") or de.get("reasoning_content")):
                    first = time.time() - t0
                content += de.get("content") or ""
            return {"wall": time.time() - t0, "first": first, "frames": frames, "content_len": len(content)}
        d = json.loads(x.read())
        return {"wall": time.time() - t0, "content": (d["choices"][0]["message"].get("content") or ""), "usage": d.get("usage")}

def bench(label, prompt_tokens, max_tokens=16, via="engine", stream=False, timeout=900):
    off = logsize()
    prompt = mkfill(prompt_tokens)
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": stream}
    url = ENGINE if via == "engine" else QAPI
    t0 = time.time()
    try:
        r = req(url, body, timeout, stream)
    except Exception as e:
        print(f"{label}: ERROR {e!r}"); return
    time.sleep(0.6)
    chunk = newlines(off)
    line = ""
    for l in chunk.splitlines():
        if "strata serve: prompt" in l: line = l.strip()
    out = {"label": label, "via": via, "client_wall": round(r["wall"], 2)}
    if stream:
        out.update(first_token=round(r["first"], 2) if r["first"] else None, frames=r["frames"], content_len=r["content_len"])
    m = re.search(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+(?:\.\d+)?) ms \(([\d.]+) tok/s\)(?:, (\d+) generated in (\d+) ms \(([\d.]+) tok/s\))?" , line)
    if m:
        out.update(prompt_tokens=int(m.group(1)), reused=int(m.group(2)), read=int(m.group(3)),
                   prefill_ms=float(m.group(4)), prefill_tok_s=float(m.group(5)),
                   gen=int(m.group(6) or 0), decode_tok_s=float(m.group(8)) if m.group(8) else None)
    print(json.dumps(out, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "prefill"):
        bench("cold_8k", 8000, 16)
        bench("cold_90k", 90000, 16)
    if which in ("all", "decode"):
        bench("decode_2k", 4000, 2000)
    if which in ("all", "ttft"):
        bench("ttft_8k_qapi", 8000, 16, via="qapi", stream=True)
