import json, struct, urllib.request, torch
from safetensors.torch import save_file

REPO="nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2"
BASE=f"https://hf-mirror.com/{REPO}/resolve/main/BF16"
INT4="/opt/models/coder390/INT4/W4A16"
bad=json.load(open("/tmp/bad_layers.json"))

def fetch(shard, start, end):
    req=urllib.request.Request(f"{BASE}/{shard}", headers={"User-Agent":"curl/8","Range":f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()

DT={"BF16":torch.bfloat16}
out={}
for i,b in enumerate(bad):
    s,e=b["off"]
    raw=fetch(b["shard"], s, e)
    t=torch.frombuffer(bytearray(raw), dtype=DT[b["dtype"]]).reshape(b["shape"])
    out[b["layer"]+".weight"]=t.clone()
    if (i+1)%20==0: print("fetched", i+1, flush=True)

save_file(out, f"{INT4}/patch_bf16.safetensors", metadata={"format":"pt"})
print("saved patch:", len(out), "tensors")

# 更新 index
idx=json.load(open(f"{INT4}/model.safetensors.index.json"))
wm=idx["weight_map"]
for b in bad:
    l=b["layer"]
    for suf in (".weight_packed",".weight_scale",".weight_shape"):
        wm.pop(l+suf, None)
    wm[l+".weight"]="patch_bf16.safetensors"
json.dump(idx, open(f"{INT4}/model.safetensors.index.json","w"), indent=1)
print("index updated:", len(wm), "entries")

# 更新 512k 配置的 ignore
cfg_p="/opt/models/coder390/INT4/W4A16-512k/config.json"
cfg=json.load(open(cfg_p))
q=cfg["text_config"].get("quantization_config") or cfg.get("quantization_config")
ign=q.setdefault("ignore", [])
ign.extend(sorted({b["layer"] for b in bad}))
json.dump(cfg, open(cfg_p,"w"), indent=2, ensure_ascii=False)
print("ignore entries:", len(q["ignore"]))
