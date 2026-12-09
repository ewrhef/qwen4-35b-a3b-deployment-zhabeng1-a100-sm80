#!/usr/bin/env python3
"""Patch SGLang 1.0.0 `W8A8Int8Config.get_quant_method` for mixed-precision checkpoints.

Why: `Avesed/Qwen4-35B-A3B-INT8-W8A8` quantizes ONLY the routed experts; its own ignore list
keeps attention / GatedDeltaNet / shared_expert / router / hyper-connection / mtp / ple /
vision / embed / lm_head in BF16.  sglang's `W8A8Int8Config.get_quant_method` checks
`should_ignore_layer(...)` FIRST and returns `UnquantizedLinearMethod()` for everything that
matches -- including `RadixAttention` (whose prefixes `...self_attn` / `...linear_attn` are in
that ignore list).  RadixAttention then calls `quant_method.create_weights(self)` with a single
argument, while `UnquantizedLinearMethod.create_weights` needs six -> TypeError at model build:

    File ".../layers/radix_attention.py", line 109, in __init__
        self.quant_method.create_weights(self)
    TypeError: UnquantizedLinearMethod.create_weights() missing 5 required positional arguments

Same trap for any ignored FusedMoE (e.g. `mtp.*` experts).  Fix = mirror what `fp8.py` does:
  * RadixAttention          -> a KV-cache method (BaseKVCacheMethod) or None
  * ignored FusedMoE        -> UnquantizedFusedMoEMethod
  * ignored LinearBase      -> UnquantizedLinearMethod
  * otherwise               -> the int8 linear / int8 Triton-MoE methods

Idempotent; `--revert` restores the shipped method.
"""
import argparse
import os
import re
import sys

MARK = "# >>> w8a8_int8 mixed-precision get_quant_method (qwen4 int8 patch) >>>"

NEW = f'''{MARK}
    def get_quant_method(self, layer, prefix):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod
        from sglang.srt.layers.quantization.unquant import (
            UnquantizedFusedMoEMethod,
            UnquantizedLinearMethod,
        )

        # KV-cache quant is decided by --kv-cache-dtype, not by this weight scheme.  Must be
        # handled before the ignore check: attention prefixes match the checkpoint's ignore
        # list, and UnquantizedLinearMethod has the wrong create_weights signature for it.
        if isinstance(layer, RadixAttention):
            return BaseKVCacheMethod(self)

        if should_ignore_layer(
            prefix, ignore=self.ignore, fused_mapping=self.packed_modules_mapping
        ):
            if isinstance(layer, FusedMoE):
                return UnquantizedFusedMoEMethod()
            return UnquantizedLinearMethod()

        if isinstance(layer, LinearBase):
            return W8A8Int8LinearMethod(self)
        if isinstance(layer, FusedMoE):
            return W8A8Int8MoEMethod(self)
        return None

'''


def find_method_block(src: str, start_marker: str = MARK) -> tuple:
    """Return (start, end) of the patched block if present."""
    i = src.find(start_marker)
    if i < 0:
        return (-1, -1)
    j = src.find("\n    def ", i + len(start_marker))
    return (i, j if j > 0 else len(src))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang_dir", required=True)
    ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()

    path = os.path.join(a.sglang_dir, "srt", "layers", "quantization", "w8a8_int8.py")
    if not os.path.isfile(path):
        print(f"ERROR: {path} not found")
        return 1
    src = open(path, encoding="utf-8").read()

    if a.revert:
        s, e = find_method_block(src)
        if s < 0:
            print("nothing to revert")
            return 0
        open(path, "w", encoding="utf-8").write(src[:s] + src[e:].lstrip("\n"))
        print("reverted")
        return 0

    s, e = find_method_block(src)
    if s >= 0:
        src = src[:s] + NEW + src[e:].lstrip("\n")
        open(path, "w", encoding="utf-8").write(src)
        print("replaced existing patched block")
        return 0

    # locate the shipped method: from "    def get_quant_method(" to the next "    def "
    m = re.search(r"\n    def get_quant_method\(", src)
    if not m:
        print("ERROR: shipped get_quant_method not found")
        return 1
    start = m.start() + 1
    nxt = src.find("\n    def ", m.end())
    if nxt < 0:
        print("ERROR: could not find end of method")
        return 1
    src = src[:start] + NEW + src[nxt + 1:]
    open(path, "w", encoding="utf-8").write(src)
    print(f"patched {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
