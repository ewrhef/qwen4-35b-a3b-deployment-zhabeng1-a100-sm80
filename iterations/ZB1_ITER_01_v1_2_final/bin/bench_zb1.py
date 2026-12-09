#!/usr/bin/env python3
"""ZB1 统一尺子（真实口径）：chat 接口、开思考、真实文本、流式、按 usage 的真实 completion_tokens 计速。
级别：quick（约 8 分钟）/ full（约 25 分钟）/ cap（容量档：最长 prefill + 单流）
输出：--out JSON，含每个场景的原始请求数据和 headline 汇总。不准修改。
"""
import argparse, json, os, random, re, statistics, threading, time, uuid
import numpy as np
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:30000")
ap.add_argument("--level", choices=["quick", "full", "cap"], default="quick")
ap.add_argument("--out", required=True)
ap.add_argument("--log", default="", help="SGLang 日志，用来提取 accept len")
ap.add_argument("--ctx", type=int, default=800000)
ap.add_argument("--mrr", type=int, default=16)
ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
ap.add_argument("--cache", default="/data/zb1/cache")
ap.add_argument("--model", default="/opt/models/qwen4-int8-loop2")
a = ap.parse_args()

PROMPTS = json.load(open(os.path.join(a.data, "prompts.json"), encoding="utf-8"))
EXTRA = {"chat_template_kwargs": {"enable_thinking": True}, "separate_reasoning": True}
SAMPLING = {"temperature": 0.6, "top_p": 0.95}
ids_path = os.path.join(a.cache, "corpus_ids.npy")
CORPUS_IDS = np.load(ids_path) if os.path.exists(ids_path) else None
_tok = None


def tok():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    return _tok


def ctx_text(n, off=0):
    if CORPUS_IDS is None:
        raise SystemExit("缺 corpus_ids.npy，先跑 build_corpus.py")
    L = len(CORPUS_IDS)
    reps = []
    need = n
    o = off % L
    while need > 0:
        take = min(need, L - o)
        reps.append(CORPUS_IDS[o:o + take])
        need -= take
        o = 0
    return tok().decode(np.concatenate(reps).tolist())


MODEL_NAME = "default"
try:
    MODEL_NAME = requests.get(a.base + "/v1/models", timeout=10).json()["data"][0]["id"]
except Exception:
    pass


def chat(msgs, max_tokens, timeout=3600, extra=None):
    body = {"model": MODEL_NAME, "messages": msgs, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, **SAMPLING, **EXTRA, **(extra or {})}
    t0 = time.perf_counter()
    tf = tl = None
    usage, finish, nchunk = None, None, 0
    content, reasoning = [], []
    try:
        with requests.post(a.base + "/v1/chat/completions", json=body, stream=True, timeout=timeout) as r:
            if r.status_code != 200:
                return {"ok": False, "err": f"http {r.status_code} {r.text[:300]}"}
            for line in r.iter_lines():
                if not line or not line.startswith(b"data:"):
                    continue
                d = line[5:].strip()
                if d == b"[DONE]":
                    break
                j = json.loads(d)
                if j.get("usage"):
                    usage = j["usage"]
                for ch in j.get("choices") or []:
                    de = ch.get("delta") or {}
                    c, rc = de.get("content") or "", de.get("reasoning_content") or ""
                    if c or rc or de.get("tool_calls"):
                        now = time.perf_counter()
                        tf = tf or now
                        tl = now
                        nchunk += 1
                        content.append(c)
                        reasoning.append(rc)
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    except Exception as e:
        return {"ok": False, "err": repr(e)[:300]}
    if usage is None or tf is None:
        return {"ok": False, "err": "no usage/no tokens"}
    ct = usage.get("completion_tokens") or 0
    det = usage.get("prompt_tokens_details") or {}
    return {"ok": True, "t0": t0, "tf": tf, "tl": tl, "ttft": tf - t0, "e2e": tl - t0,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": ct,
            "cached_tokens": det.get("cached_tokens"), "chunks": nchunk, "finish": finish,
            "decode_tps": (ct - 1) / (tl - tf) if ct > 1 and tl > tf else None,
            "content": "".join(content)[-400:], "reasoning_len": sum(map(len, reasoning))}


def uniq():
    return {"role": "system", "content": f"会话 {uuid.uuid4().hex}。你是一个严谨的助手。"}


def accept_from_log(off0):
    if not a.log or not os.path.exists(a.log):
        return None
    with open(a.log, "rb") as f:
        f.seek(off0)
        txt = f.read().decode(errors="ignore")
    v = [float(x) for x in re.findall(r"accept len: ([\d.]+)", txt)]
    return round(statistics.mean(v), 3) if v else None


def logpos():
    return os.path.getsize(a.log) if a.log and os.path.exists(a.log) else 0


def steady_tps(rs):
    ok = [r for r in rs if r.get("ok") and r.get("completion_tokens", 0) > 1 and r["tl"] > r["tf"]]
    if not ok:
        return None
    T0, T1 = min(r["tf"] for r in ok), max(r["tl"] for r in ok)
    if T1 - T0 < 2:
        return None
    lo, hi = T0 + 0.2 * (T1 - T0), T0 + 0.8 * (T1 - T0)
    tot = 0.0
    for r in ok:
        rate = (r["completion_tokens"] - 1) / (r["tl"] - r["tf"])
        tot += rate * max(0.0, min(hi, r["tl"]) - max(lo, r["tf"]))
    return tot / (hi - lo)


def run_conc(name, C, rounds, max_tokens, ctx_tokens=0):
    off0 = logpos()
    res, lock = [], threading.Lock()
    bar = threading.Barrier(C)
    base_ctx = ctx_text(ctx_tokens, 7919) if ctx_tokens else ""

    def w(i):
        bar.wait()
        for k in range(rounds):
            p = PROMPTS[(i * rounds + k) % len(PROMPTS)]
            u = (base_ctx + "\n\n上面是参考资料。\n\n" + p) if ctx_tokens else p
            r = chat([uniq(), {"role": "user", "content": u}], max_tokens)
            with lock:
                res.append(r)

    ths = [threading.Thread(target=w, args=(i,)) for i in range(C)]
    t0 = time.perf_counter()
    [t.start() for t in ths]
    [t.join() for t in ths]
    wall = time.perf_counter() - t0
    ok = [r for r in res if r.get("ok")]
    dt = [r["decode_tps"] for r in ok if r.get("decode_tps")]
    out = {"C": C, "n": len(res), "ok": len(ok), "errors": [r.get("err") for r in res if not r.get("ok")][:5],
           "wall_s": round(wall, 2), "steady_tps": steady_tps(res),
           "makespan_tps": sum(r["completion_tokens"] for r in ok) / wall if ok else None,
           "per_req_decode_tps_median": statistics.median(dt) if dt else None,
           "ttft_median_s": statistics.median([r["ttft"] for r in ok]) if ok else None,
           "completion_tokens_median": statistics.median([r["completion_tokens"] for r in ok]) if ok else None,
           "hit_max_frac": sum(1 for r in ok if r["finish"] == "length") / max(1, len(ok)),
           "accept_len": accept_from_log(off0),
           "raw": [{k: v for k, v in r.items() if k not in ("t0", "tf", "tl")} for r in res]}
    print(f"[{name}] C={C} ok={len(ok)}/{len(res)} steady={out['steady_tps']} per_req={out['per_req_decode_tps_median']} "
          f"ttft={out['ttft_median_s']} accept={out['accept_len']}", flush=True)
    return out


def run_prefill(name, n_tokens, reps):
    rs = []
    for k in range(reps):
        txt = ctx_text(n_tokens, 104729 * (k + 1))
        r = chat([uniq(), {"role": "user", "content": txt + "\n\n用一句话概括上文。"}], 1, extra={"chat_template_kwargs": {"enable_thinking": False}})
        if r.get("ok"):
            r["prefill_tps"] = r["prompt_tokens"] / r["ttft"]
        rs.append({k2: v for k2, v in r.items() if k2 not in ("t0", "tf", "tl")})
    ok = [r for r in rs if r.get("ok")]
    out = {"n_tokens": n_tokens, "ok": len(ok), "n": len(rs), "errors": [r.get("err") for r in rs if not r.get("ok")][:3],
           "ttft_median_s": statistics.median([r["ttft"] for r in ok]) if ok else None,
           "prefill_tps_median": statistics.median([r["prefill_tps"] for r in ok]) if ok else None, "raw": rs}
    print(f"[{name}] {n_tokens} tok ttft={out['ttft_median_s']} tps={out['prefill_tps_median']}", flush=True)
    return out


def run_multiturn(name, hist_tokens):
    msgs = [uniq(), {"role": "user", "content": ctx_text(hist_tokens, 31337) + "\n\n先读完上面的资料，告诉我它主要讲了什么。"}]
    turns = []
    follow = ["其中最关键的三个技术点是什么？", "把第二点展开讲讲，并给出一个例子。"]
    for t in range(3):
        r = chat(msgs, 256)
        turns.append({k: v for k, v in r.items() if k not in ("t0", "tf", "tl")})
        if not r.get("ok"):
            break
        msgs.append({"role": "assistant", "content": r["content"] or "好的。"})
        if t < 2:
            msgs.append({"role": "user", "content": follow[t]})
    g = lambda i, k: turns[i].get(k) if i < len(turns) and turns[i].get("ok") else None
    out = {"hist_tokens": hist_tokens, "ttft_t1_s": g(0, "ttft"), "ttft_t2_s": g(1, "ttft"), "ttft_t3_s": g(2, "ttft"),
           "cached_t2": g(1, "cached_tokens"), "cached_t3": g(2, "cached_tokens"), "turns": turns}
    print(f"[{name}] ttft t1={out['ttft_t1_s']} t2={out['ttft_t2_s']} t3={out['ttft_t3_s']} cached={out['cached_t2']}", flush=True)
    return out


S = {}
t_start = time.time()
# 预热（不计入）
chat([uniq(), {"role": "user", "content": "你好，简单介绍一下你自己。"}], 64)
if a.level in ("quick", "full"):
    S["c1_short"] = run_conc("c1_short", 1, 3, 1024)
    S["c16"] = run_conc("c16", 16, 1, 1024)
    S["prefill_8k"] = run_prefill("prefill_8k", 8192, 2)
    S["multiturn_20k"] = run_multiturn("multiturn_20k", 20000)
    if a.level == "quick" and a.mrr > 16:
        S["c32"] = run_conc("c32", 32, 1, 1024)  # ZB1.1：并发档必须测高并发
if a.level == "full":
    S["c1_30k"] = run_conc("c1_30k", 1, 2, 1024, ctx_tokens=30000)
    S["c4"] = run_conc("c4", 4, 1, 1024)
    S["c32"] = run_conc("c32", 32, 1, 1024)
    for n in (32768, 131072, 524288, 1000000):
        if n + 4096 <= a.ctx:
            S[f"prefill_{n//1024}k"] = run_prefill(f"prefill_{n//1024}k", n, 1 if n > 200000 else 2)
if a.level == "cap":
    n = min(a.ctx - 8192, 2000000)
    S[f"prefill_cap_{n//1024}k"] = run_prefill("prefill_cap", n, 1)
    S["c1_short"] = run_conc("c1_short", 1, 2, 512)

g = lambda s, k: (S.get(s) or {}).get(k)
head = {"c1_short_tps": g("c1_short", "per_req_decode_tps_median"), "c1_30k_tps": g("c1_30k", "per_req_decode_tps_median"),
        "c4_tps": g("c4", "steady_tps"), "c16_tps": g("c16", "steady_tps"), "c32_tps": g("c32", "steady_tps"),
        "prefill_8k_tps": g("prefill_8k", "prefill_tps_median"), "prefill_32k_tps": g("prefill_32k", "prefill_tps_median"),
        "prefill_128k_tps": g("prefill_128k", "prefill_tps_median"), "prefill_512k_s": g("prefill_512k", "ttft_median_s"),
        "prefill_976k_s": g("prefill_976k", "ttft_median_s"),
        "mt_ttft_t2_s": g("multiturn_20k", "ttft_t2_s"), "mt_ttft_t3_s": g("multiturn_20k", "ttft_t3_s"),
        "accept_len_c1": g("c1_short", "accept_len"), "accept_len_c16": g("c16", "accept_len")}
for k, v in S.items():
    if k.startswith("prefill_cap"):
        head["prefill_cap_tokens"], head["prefill_cap_s"] = v["n_tokens"], v["ttft_median_s"]
n_err = sum(len(v.get("errors") or []) for v in S.values() if isinstance(v, dict))
head["error_count"] = n_err
out = {"level": a.level, "base": a.base, "elapsed_s": round(time.time() - t_start, 1), "headline": head, "scenarios": S,
       "sampling": SAMPLING, "extra": EXTRA}
json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(head, ensure_ascii=False, indent=1))
