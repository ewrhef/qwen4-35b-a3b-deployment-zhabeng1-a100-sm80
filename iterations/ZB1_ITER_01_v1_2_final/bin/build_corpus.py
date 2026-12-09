#!/usr/bin/env python3
"""把 data/corpus.txt 用生产模型 tokenizer 切成 token id，存 /data/zb1/cache/corpus_ids.npy（bench 和 KL 共用）。"""
import os, sys, time
import numpy as np
from transformers import AutoTokenizer

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = sys.argv[1] if len(sys.argv) > 1 else "/opt/models/qwen4-int8-loop2"
os.makedirs("/data/zb1/cache", exist_ok=True)
tk = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
txt = open(os.path.join(PKG, "data", "corpus.txt"), encoding="utf-8").read()
t0 = time.time()
ids = []
step = 200000
for i in range(0, len(txt), step):
    ids.extend(tk(txt[i:i + step], add_special_tokens=False)["input_ids"])
ids = np.array(ids, np.int32)
np.save("/data/zb1/cache/corpus_ids.npy", ids)
print(f"chars={len(txt)} tokens={len(ids)} is_fast={getattr(tk,'is_fast',None)} {time.time()-t0:.1f}s")
assert len(ids) > 1_100_000, "语料不足 1.1M token"
