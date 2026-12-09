#!/usr/bin/env python3
"""Synthetic test for 30_prepare_draft.py. CPU torch is enough - no GPU needed.

Builds a tiny fake draft (FP8 weight + scale, plus a plain BF16 tensor), runs the
converter, then checks: scale_inv dropped, dtype is BF16, and the dequantized values
equal ``fp8_weight * scale``.
"""
import json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = "/tmp/draft_test"
SRC, DST = os.path.join(D, "src"), os.path.join(D, "dst")

try:
    import torch
    from safetensors.torch import save_file, load_file
except Exception as e:
    print("SKIP: torch/safetensors not available (%s)" % e)
    sys.exit(0)

shutil.rmtree(D, ignore_errors=True)
os.makedirs(SRC)
g = torch.Generator().manual_seed(0)
W = torch.randn(256, 256, generator=g).to(torch.float8_e4m3fn)
SCALE = torch.tensor([[0.01, 0.02], [0.03, 0.04]], dtype=torch.bfloat16)  # 2x2 blocks of 128
B = torch.randn(32, 16, generator=g).to(torch.bfloat16)
# odd trailing dim: scale covers 2x2 blocks but weight is only 192 wide -> must be sliced
W2 = torch.randn(256, 192, generator=g).to(torch.float8_e4m3fn)
SCALE2 = torch.tensor([[0.005, 0.007], [0.011, 0.013]], dtype=torch.bfloat16)
try:
    save_file({"a.weight": W, "a.weight_scale_inv": SCALE,
               "b.weight": B, "c.weight_scale_inv": torch.ones(4, dtype=torch.bfloat16),
               "d.weight": W2, "d.weight_scale_inv": SCALE2},
              os.path.join(SRC, "model.safetensors"))
except Exception as e:
    print("SKIP: safetensors cannot write fp8 here (%s)" % e)
    sys.exit(0)
json.dump({"quantization_config": {"quant_method": "fp8"}, "torch_dtype": "float8_e4m3fn",
           "dflash_config": {"block_size": 8}},
          open(os.path.join(SRC, "config.json"), "w"))

print("running converter ...")
rc = subprocess.run([sys.executable, os.path.join(HERE, "30_prepare_draft.py"),
                     "--src", SRC, "--dst", DST]).returncode
if rc != 0:
    print("  FAIL  converter exited", rc)
    sys.exit(1)

out = load_file(os.path.join(DST, "model.safetensors"))
fails = []
def chk(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond else "  " + str(detail)))
    if not cond:
        fails.append(name)

chk("scale_inv dropped", not any(k.endswith("weight_scale_inv") for k in out), sorted(out))
chk("keys preserved", set(out) == {"a.weight", "b.weight", "d.weight"}, sorted(out))
chk("all BF16", all(v.dtype == torch.bfloat16 for v in out.values()),
    {k: str(v.dtype) for k, v in out.items()})
exp = (W.to(torch.bfloat16).float() * SCALE.repeat_interleave(128, 0).repeat_interleave(128, 1)[:256, :256].to(torch.bfloat16).float()).to(torch.bfloat16)
chk("fp8 dequantized correctly", torch.equal(out["a.weight"], exp),
    (out["a.weight"].float() - exp.float()).abs().max().item())
chk("plain BF16 passed through", torch.equal(out["b.weight"], B))
exp2 = (W2.to(torch.bfloat16).float() *
        SCALE2.repeat_interleave(128, 0).repeat_interleave(128, 1)[:256, :192].to(torch.bfloat16).float()).to(torch.bfloat16)
chk("odd trailing dim sliced correctly",
    torch.equal(out["d.weight"], exp2),
    (out["d.weight"].float() - exp2.float()).abs().max().item())
chk("shapes kept", tuple(out["a.weight"].shape) == (256, 256), tuple(out["a.weight"].shape))
cfg = json.load(open(os.path.join(DST, "config.json")))
chk("quantization_config dropped", "quantization_config" not in cfg)
chk("config dtype bfloat16", cfg.get("dtype") == "bfloat16")
chk("block_size forced to 12 (production value)",
    (cfg.get("dflash_config") or {}).get("block_size") == 12,
    cfg.get("dflash_config"))

print()
print("RESULT:", "DRAFT_CONVERT_OK" if not fails else str(len(fails)) + " FAIL")
sys.exit(1 if fails else 0)
