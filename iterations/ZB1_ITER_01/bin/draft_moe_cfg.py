#!/usr/bin/env python3
"""v1.2.1：给草稿模型的 bf16 MoE（E=256,N=512）补 Triton tile 配置。
来源：Pod 现有 int8_w8a8 N=512 配置（同 E、同 N、同卡，只是 dtype 不同）。tile 形状对 bf16 同样合法，是否更快由 draftcfg 档实测决定。
用法：draft_moe_cfg.py install | --revert | status
- 只新建两个文件（主 + _down），不覆盖已存在的同名文件；安装清单写 /data/zb1/cache/draft_moe_cfg.json，--revert 只删清单里的文件。
"""
import json, os, shutil, sys
D = "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0"
SRC = "E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True{}.json"
DST = "E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB{}.json"
MAN = "/data/zb1/cache/draft_moe_cfg.json"
cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
if cmd == "install":
    done = []
    for suf in ("", "_down"):
        s, d = os.path.join(D, SRC.format(suf)), os.path.join(D, DST.format(suf))
        if not os.path.exists(s): sys.exit(f"[FAIL] 源配置不存在 {s}")
        json.load(open(s))  # 校验是合法 JSON
        if os.path.exists(d): print("exists, skip", d); continue
        shutil.copyfile(s, d); done.append(d)
    os.makedirs(os.path.dirname(MAN), exist_ok=True)
    prev = json.load(open(MAN)) if os.path.exists(MAN) else []
    json.dump(sorted(set(prev + done)), open(MAN, "w"), indent=1)
    print("DRAFT_MOE_CFG_INSTALLED", done)
elif cmd == "--revert":
    for d in (json.load(open(MAN)) if os.path.exists(MAN) else []):
        if os.path.exists(d): os.remove(d); print("removed", d)
    if os.path.exists(MAN): os.remove(MAN)
    print("DRAFT_MOE_CFG_REVERTED")
else:
    print(json.dumps({"installed": json.load(open(MAN)) if os.path.exists(MAN) else [],
                      "present": [f for f in os.listdir(D) if f.startswith("E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB")]}, indent=1))
