#!/usr/bin/env python3
"""ZB1 精度尺子（不是做题，是数值漂移）。
dump     ：24 段 × 1024 token 的语料做 teacher-forcing，取每个位置真实 token 的 logprob 和 top-20 → npz
compare  ：x.npz 对 ref.npz：dNLL（核心指标）、top1 一致率、近似 KL（ref top20 支撑集）
selfcons ：8 个思考提示 greedy 生成 192 token（走 decode/verify 路径），再把同一序列走一遍 prefill，
           比较两条路径的 logprob 和 argmax 是否一致 → 检查 decode 专用 kernel（dp4a、HC smallM 等）有没有 bug
"""
import argparse, json, os, sys
import numpy as np
import requests

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["dump", "compare", "selfcons"])
ap.add_argument("--base", default="http://127.0.0.1:30000")
ap.add_argument("--out")
ap.add_argument("--ref")
ap.add_argument("--x")
ap.add_argument("--cache", default="/data/zb1/cache")
ap.add_argument("--model", default="/opt/models/qwen4-int8-loop2")
ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
a = ap.parse_args()
K, NS, L = 20, 24, 1024


def gen(payload, timeout=600):
    r = requests.post(a.base + "/generate", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def parse_top(tops, n):
    ids = np.full((n, K), -1, np.int32)
    lps = np.full((n, K), -1e4, np.float32)
    for i, t in enumerate(tops[:n]):
        if not t:
            continue
        for k, e in enumerate(t[:K]):
            lps[i, k], ids[i, k] = e[0], e[1]
    return ids, lps


if a.mode == "dump":
    ids_all = np.load(os.path.join(a.cache, "corpus_ids.npy"))
    offs = np.linspace(0, len(ids_all) - L - 1, NS).astype(int)
    TL = np.zeros((NS, L), np.float32)
    TI = np.zeros((NS, L, K), np.int32)
    TP = np.zeros((NS, L, K), np.float32)
    for s, o in enumerate(offs):
        x = ids_all[o:o + L].tolist()
        j = gen({"input_ids": x, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                 "return_logprob": True, "logprob_start_len": 0, "top_logprobs_num": K})
        mi = j["meta_info"]
        tl = mi["input_token_logprobs"]
        for i, e in enumerate(tl[:L]):
            TL[s, i] = e[0] if e[0] is not None else 0.0
        TI[s], TP[s] = parse_top(mi["input_top_logprobs"], L)
        print(f"dump {s+1}/{NS}", flush=True)
    np.savez_compressed(a.out, tok_lp=TL, top_ids=TI, top_lp=TP, offs=offs)
    print("saved", a.out)

elif a.mode == "compare":
    R, X = np.load(a.ref), np.load(a.x)
    # 位置 i 的 input_top_logprobs 是“预测位置 i 的 token”的分布；第 0 位无效
    rl, xl = R["tok_lp"][:, 1:], X["tok_lp"][:, 1:]
    ri, xi = R["top_ids"][:, 1:], X["top_ids"][:, 1:]
    rp, xp = R["top_lp"][:, 1:], X["top_lp"][:, 1:]
    nll_r, nll_x = float(-rl.mean()), float(-xl.mean())
    top1 = float((ri[..., 0] == xi[..., 0]).mean())
    pr = np.exp(rp)
    pr = pr / np.clip(pr.sum(-1, keepdims=True), 1e-9, None)
    floor = xp.min(-1, keepdims=True) - 1.0
    xmap = np.where(ri[..., :, None] == xi[..., None, :], xp[..., None, :], -np.inf).max(-1)
    xmap = np.where(np.isfinite(xmap), xmap, np.broadcast_to(floor, xmap.shape))
    kl = (pr * (rp - xmap)).sum(-1)
    out = {"nll_ref": nll_r, "nll_x": nll_x, "dnll": nll_x - nll_r, "top1_agree": top1,
           "kl_mean": float(kl.mean()), "kl_p99": float(np.percentile(kl, 99)),
           "abs_dlogprob_mean": float(np.abs(rl - xl).mean())}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))

else:
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    prompts = json.load(open(os.path.join(a.data, "prompts.json"), encoding="utf-8"))[:8]
    dl, agree, n = [], 0, 0
    for p in prompts:
        ids = tk.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True,
                                     enable_thinking=True)
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        g = gen({"input_ids": ids, "sampling_params": {"max_new_tokens": 192, "temperature": 0},
                 "return_logprob": True, "logprob_start_len": len(ids)})
        ot = g["meta_info"]["output_token_logprobs"]
        out_ids = [e[1] for e in ot]
        out_lp = np.array([e[0] for e in ot], np.float64)
        f = gen({"input_ids": ids + out_ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                 "return_logprob": True, "logprob_start_len": len(ids), "top_logprobs_num": 1})
        mi = f["meta_info"]
        pl = np.array([e[0] if e[0] is not None else np.nan for e in mi["input_token_logprobs"]], np.float64)
        tops = mi["input_top_logprobs"]
        # 对齐：prefill 返回从 logprob_start_len 开始，第 j 个对应 out_ids[j]
        m = min(len(out_ids), len(pl))
        d = np.abs(pl[:m] - out_lp[:m])
        dl.extend(d[np.isfinite(d)].tolist())
        for j in range(m):
            if tops[j]:
                n += 1
                agree += int(tops[j][0][1] == out_ids[j])
    out = {"sc_mean_abs_dlp": float(np.mean(dl)) if dl else None, "sc_p99_abs_dlp": float(np.percentile(dl, 99)) if dl else None,
           "sc_argmax_agree": agree / n if n else None, "sc_tokens": n}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))
