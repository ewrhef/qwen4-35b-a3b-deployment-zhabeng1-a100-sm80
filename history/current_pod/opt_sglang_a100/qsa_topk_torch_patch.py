import re, shutil, sys, pathlib

K = pathlib.Path("/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/attention/qsa/kernel.py")
HELPER = '''
def _qsa_topk_torch_on(logits: torch.Tensor) -> bool:
    import os
    return os.environ.get("QSA_TOPK_TORCH", "1") == "1" and logits.shape[0] <= 64


def _qsa_topk_torch(logits, starts, lengths, topk):
    """Atomic-free, capture-safe top-k: exact set + canonical (id-descending) order.

    fast_topk_v2 uses histogram + atomic slot reservation: the returned set is
    occasionally different when scores tie (fp8 rounding), and the order is a
    permutation per call.  torch.topk has no atomics, so both set and order are
    fixed; we then sort ids descending so downstream gathers K/V in one order.
    """
    rows, width = logits.shape
    if width < topk:
        logits = torch.nn.functional.pad(logits, (0, topk - width), value=float("-inf"))
        width = topk
    pos = torch.arange(width, device=logits.device, dtype=torch.int32).unsqueeze(0)
    s = starts.to(torch.int32).unsqueeze(1)
    e = (starts + lengths).to(torch.int32).unsqueeze(1)
    inside = (pos >= s) & (pos < e)
    masked = logits.masked_fill(~inside, float("-inf"))
    idx = torch.topk(masked, topk, dim=-1).indices.to(torch.int32)
    sel = torch.arange(topk, device=logits.device, dtype=torch.int32).unsqueeze(0)
    width_per_row = torch.minimum(lengths.to(torch.int32), torch.full_like(lengths.to(torch.int32), topk)).unsqueeze(1)
    out = torch.where(sel < width_per_row, idx - starts.to(torch.int32).unsqueeze(1),
                      torch.full_like(idx, -1))
    return _qsa_canonical(out)

'''

def main():
    src = K.read_text()
    if "QSA_TOPK_TORCH" in src:
        print("ALREADY_PATCHED")
        return 0
    assert "\ndef qsa_fast_topk(" in src
    src = src.replace("\ndef qsa_fast_topk(", HELPER + "\ndef qsa_fast_topk(", 1)
    old = "    if logits.is_cuda:\n"
    assert old in src
    new = ("    if logits.is_cuda:\n"
           "        if _qsa_topk_torch_on(logits):\n"
           "            return _qsa_topk_torch(logits, starts, lengths, topk)\n")
    src = src.replace(old, new, 1)
    shutil.copy2(K, str(K) + ".bak-topktorch")
    K.write_text(src)
    print("PATCHED", K)
    return 0

sys.exit(main())
