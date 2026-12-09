#!/usr/bin/env python3
"""T18：FR-Spec 草稿热词表。用当前在线服务（base 档）生成约 30 万输出 token，加语料词频，取 top16K/32K（始终包含全部特殊 token），
存 /data/zb1/tokmap/hot{16k,32k}.pt（SGLang --speculative-token-map 读 torch.load 的 int64 张量）。"""
import json, os, random, threading, collections
import numpy as np, requests, torch
from transformers import AutoTokenizer
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = "/opt/models/qwen4-int8-loop2"; O = "/data/zb1/results/ITER_01/tokmap"; os.makedirs(O, exist_ok=True); os.makedirs("/data/zb1/tokmap", exist_ok=True)
tk = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
P = json.load(open(os.path.join(PKG, "data", "prompts.json"), encoding="utf-8"))
jobs = [(p, s) for s in range(6) for p in P]; random.Random(1).shuffle(jobs)
outs, lock = [], threading.Lock()
def w(sub):
    for p, s in sub:
        ids = tk.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True, enable_thinking=True)
        if isinstance(ids, dict): ids = ids["input_ids"]
        try:
            j = requests.post("http://127.0.0.1:30000/generate", json={"input_ids": ids, "sampling_params": {"max_new_tokens": 1024, "temperature": 0.6, "top_p": 0.95, "seed": s},
                              "return_logprob": True, "logprob_start_len": len(ids)}, timeout=900).json()
            o = [e[1] for e in j["meta_info"]["output_token_logprobs"]]
        except Exception as e:
            o = []
        with lock: outs.append(o)
ths = [threading.Thread(target=w, args=(jobs[i::16],)) for i in range(16)]
[t.start() for t in ths]; [t.join() for t in ths]
train = [x for i, o in enumerate(outs) if i % 4 for x in o]; held = [x for i, o in enumerate(outs) if i % 4 == 0 for x in o]
cnt = collections.Counter(train)
for k in cnt: cnt[k] *= 5
ids = np.load("/data/zb1/cache/corpus_ids.npy"); cnt.update(collections.Counter(ids.tolist()))
special = set(tk.all_special_ids) | set(tk.get_added_vocab().values())
rep = {"gen_tokens": len(train) + len(held), "special": len(special)}
for K in (16384, 32768):
    top = [t for t, _ in cnt.most_common() if t not in special][:K - len(special)]
    hot = sorted(set(top) | special)
    torch.save(torch.tensor(hot, dtype=torch.int64), f"/data/zb1/tokmap/hot{K//1024}k.pt")
    hs = set(hot); rep[f"coverage_{K//1024}k"] = sum(1 for x in held if x in hs) / max(1, len(held)); rep[f"size_{K//1024}k"] = len(hot)
rep["tokmap_size"] = rep["size_32k"]; rep["coverage"] = rep["coverage_32k"]
json.dump(rep, open(O + "/report.json", "w"), indent=1); json.dump({"tokmap_size": rep["tokmap_size"], "coverage": rep["coverage"]}, open(O + "/metrics.json", "w"))
print(json.dumps(rep, indent=1))
