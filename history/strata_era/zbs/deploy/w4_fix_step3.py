import json, os, torch
from safetensors.torch import load_file, save_file

INT4="/opt/models/coder390/INT4/W4A16"
P=f"{INT4}/patch_bf16.safetensors"
t=load_file(P)
print("patch tensors:", len(t))

# in_proj_a + in_proj_b -> in_proj_ba (dim0 concat)
out={}
by_layer={}
for k,v in t.items():
    if ".in_proj_a.weight" in k:
        by_layer.setdefault(k.replace(".in_proj_a.weight",""), {})["a"]=v
    elif ".in_proj_b.weight" in k:
        by_layer.setdefault(k.replace(".in_proj_b.weight",""), {})["b"]=v
    else:
        out[k]=v
fused=0
for base,d in by_layer.items():
    if "a" in d and "b" in d:
        out[base+".in_proj_ba.weight"]=torch.cat([d["a"], d["b"]], dim=0).contiguous()
        fused+=1
print("fused:", fused, "-> total", len(out))
save_file(out, P, metadata={"format":"pt"})

idx=json.load(open(f"{INT4}/model.safetensors.index.json")); wm=idx["weight_map"]
changed=0
for base in by_layer:
    for suf in (".in_proj_a.weight",".in_proj_b.weight",
                ".in_proj_a.weight_packed",".in_proj_a.weight_scale",".in_proj_a.weight_shape",
                ".in_proj_b.weight_packed",".in_proj_b.weight_scale",".in_proj_b.weight_shape"):
        if wm.pop(base+suf, None) is not None: changed+=1
    wm[base+".in_proj_ba.weight"]="patch_bf16.safetensors"
json.dump(idx, open(f"{INT4}/model.safetensors.index.json","w"), indent=1)
print("index changed:", changed, "entries; total", len(wm))

cfg_p="/opt/models/coder390/INT4/W4A16-512k/config.json"
cfg=json.load(open(cfg_p)); q=cfg["text_config"].get("quantization_config") or cfg.get("quantization_config")
ign=set(q.get("ignore") or [])
ign={i for i in ign if not (i.endswith("in_proj_a") or i.endswith("in_proj_b"))}
for base in by_layer: ign.add(base+".in_proj_ba")
q["ignore"]=sorted(ign)
json.dump(cfg, open(cfg_p,"w"), indent=2, ensure_ascii=False)
print("ignore:", len(q["ignore"]), "| sample:", q["ignore"][:2])
