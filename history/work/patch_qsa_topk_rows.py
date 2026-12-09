#!/usr/bin/env python3
"""Make QSA's torch top-k path cover prefill rows too (deterministic, no 4x tax).

Default QSA_TOPK_TORCH=1 only applies when rows <= 64 (decode). Prefill rows
(e.g. 8192 per chunk) fall into the JIT fast_topk / fast_topk_v2 kernels, whose
histogram+atomic slot reservation can pick a *different set* on ties, which is
the residual source of cross-process logprob drift. This patch raises the row
limit to a configurable env (QSA_TOPK_TORCH_MAX_ROWS, default keeps 64).
"""
import sys

P = ("/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/"
     "attention/qsa/kernel.py")

OLD = '''def _qsa_topk_torch_on(logits: torch.Tensor) -> bool:
    import os
    return os.environ.get("QSA_TOPK_TORCH", "1") == "1" and logits.shape[0] <= 64'''

NEW = '''def _qsa_topk_torch_on(logits: torch.Tensor) -> bool:
    import os
    lim = int(os.environ.get("QSA_TOPK_TORCH_MAX_ROWS", "64"))
    return os.environ.get("QSA_TOPK_TORCH", "1") == "1" and logits.shape[0] <= lim'''


def main():
    s = open(P).read()
    if "QSA_TOPK_TORCH_MAX_ROWS" in s:
        print("already patched")
        return
    if OLD not in s:
        print("FAIL: anchor not found")
        sys.exit(1)
    open(P, "w").write(s.replace(OLD, NEW, 1))
    print("PATCHED")


main()
