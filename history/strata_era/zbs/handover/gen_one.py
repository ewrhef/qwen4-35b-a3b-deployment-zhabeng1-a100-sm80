#!/usr/bin/env python3
import argparse, json, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", default="http://127.0.0.1:8000")
ap.add_argument("--model", default="skystar-67-helium")
ap.add_argument("--max-tokens", type=int, default=96000)
ap.add_argument("--temperature", type=float, default=0.85)
ap.add_argument("--thinking", action="store_true")
a = ap.parse_args()

prompt = open(a.prompt_file, encoding="utf-8").read().strip()
body = {
    "model": a.model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": a.max_tokens,
    "temperature": a.temperature,
    "top_p": 0.95,
    "stream": True,
    "stream_options": {"include_usage": True},
    "chat_template_kwargs": {"enable_thinking": bool(a.thinking)},
}
req = urllib.request.Request(a.base + "/v1/chat/completions",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time(); ttft = None; chunks = []; usage = None; reasoning = 0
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
            if delta.get("reasoning_content"):
                reasoning += len(delta["reasoning_content"])
                if ttft is None: ttft = time.time() - t0
            if delta.get("content"):
                if ttft is None: ttft = time.time() - t0
                chunks.append(delta["content"])
text = "".join(chunks)
open(a.out, "w", encoding="utf-8").write(text)
print(json.dumps({"out": a.out, "chars": len(text), "reasoning_chars": reasoning,
                  "ttft": round(ttft or 0, 2), "total": round(time.time() - t0, 1),
                  "usage": usage}, ensure_ascii=False))
