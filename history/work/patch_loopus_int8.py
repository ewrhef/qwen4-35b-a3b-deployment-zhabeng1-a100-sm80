#!/usr/bin/env python3
"""Make Qwen4LoopUSRuntime.merge_core_lora_into_bf16_layers int8-aware.

LoopUS merges the shared core LoRA into the p=0 modules (all passes alias them).
Those modules are now W8A8 int8, so the merge must dequantize only the affected
rows, add the delta, then requantize those rows with a fresh per-channel scale.
"""
import sys

P = ("/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/"
     "qwen4_loopus_port.py")

OLD_FN = '''        def add_delta(w: torch.Tensor, row0: int, key: str):
            A = self._lora[f"{key}.lora_A"].to(w.device, torch.float32)
            B = self._lora[f"{key}.lora_B"].to(w.device, torch.float32)
            d = (B @ A) * self.lora_scale
            if w.dtype != torch.bfloat16:
                raise RuntimeError(f"LoopUS merge needs BF16 weight for {key}, got {w.dtype}")
            w.data[row0: row0 + d.shape[0]].add_(d.to(torch.bfloat16))
'''

NEW_FN = '''        def add_delta(m, row0: int, key: str):
            w = m.weight
            sc = getattr(m, "weight_scale", None)
            A = self._lora[f"{key}.lora_A"].to(w.device, torch.float32)
            B = self._lora[f"{key}.lora_B"].to(w.device, torch.float32)
            d = (B @ A) * self.lora_scale
            n = d.shape[0]
            if w.dtype == torch.bfloat16:
                w.data[row0: row0 + n].add_(d.to(torch.bfloat16))
                return
            if w.dtype == torch.int8 and sc is not None:
                rows = slice(row0, row0 + n)
                wdeq = w.data[rows].float() * sc.data[rows].float()
                wdeq = wdeq + d
                amax = wdeq.abs().amax(dim=1, keepdim=True)
                ns = (amax / 127.0).clamp(min=1e-8)
                w.data[rows] = torch.round(wdeq / ns).clamp(-127, 127).to(torch.int8)
                sc.data[rows] = ns.to(sc.data.dtype)
                return
            raise RuntimeError(
                f"LoopUS merge unsupported weight for {key}: dtype={w.dtype} "
                f"scale={None if sc is None else sc.dtype}")
'''

CALLS = [
    ("add_delta(se.gate_up_proj.weight,", "add_delta(se.gate_up_proj,"),
    ("add_delta(se.down_proj.weight,", "add_delta(se.down_proj,"),
    ("add_delta(layer.linear_attn.in_proj_qkvz.weight,",
     "add_delta(layer.linear_attn.in_proj_qkvz,"),
    ("add_delta(layer.linear_attn.out_proj.weight,",
     "add_delta(layer.linear_attn.out_proj,"),
    ("add_delta(layer.qkv_proj.weight,", "add_delta(layer.qkv_proj,"),
    ("add_delta(layer.o_proj.weight,", "add_delta(layer.o_proj,"),
]


def main():
    s = open(P).read()
    if "def add_delta(m, row0: int, key: str):" in s:
        print("already patched")
        return
    if OLD_FN not in s:
        print("FAIL: add_delta anchor not found")
        sys.exit(1)
    s = s.replace(OLD_FN, NEW_FN, 1)
    for a, b in CALLS:
        if a not in s:
            print("FAIL: call anchor not found:", a)
            sys.exit(1)
        s = s.replace(a, b)
    open(P, "w").write(s)
    print("PATCHED")


main()
