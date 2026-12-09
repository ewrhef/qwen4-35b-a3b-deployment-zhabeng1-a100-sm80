import re, shutil, os, py_compile

P = "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/attention/qsa/kernel.py"
BAK = "/data/control/kernel.py.bak.detso"
if not os.path.exists(BAK):
    shutil.copy(P, BAK)
src = open(P).read()

HEADER = '''
_QSA_DET_LIB = None


def _qsa_det_lib():
    global _QSA_DET_LIB
    if _QSA_DET_LIB is None:
        import ctypes, os
        lib = ctypes.CDLL(os.environ.get("QSA_DET_TOPK_SO", "/opt/qwen4_sm80_ops_v4.so"))
        lib.qsa_det_topk_f32.restype = ctypes.c_int
        lib.qsa_det_topk_bf16.restype = ctypes.c_int
        _QSA_DET_LIB = lib
    return _QSA_DET_LIB


def _qsa_det_topk_cuda(logits, starts, lengths, topk):
    import ctypes, torch
    rows, width = logits.shape
    out = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    st = starts.to(torch.int32).contiguous()
    ln = lengths.to(torch.int32).contiguous()
    lib = _qsa_det_lib()
    stream = torch.cuda.current_stream(logits.device).cuda_stream
    fn = lib.qsa_det_topk_f32 if logits.dtype == torch.float32 else lib.qsa_det_topk_bf16
    rc = fn(ctypes.c_void_p(logits.data_ptr()), ctypes.c_void_p(st.data_ptr()),
            ctypes.c_void_p(ln.data_ptr()), ctypes.c_void_p(out.data_ptr()),
            rows, width, topk, 1, ctypes.c_void_p(stream))
    if rc != 0:
        raise RuntimeError("qsa_det_topk failed rc=%d" % rc)
    return out
'''

anchor = "def _qsa_topk_torch_on(logits: torch.Tensor) -> bool:"
assert anchor in src
src = src.replace(anchor, HEADER.strip("\n") + "\n\n\n" + anchor, 1)

old = """    rows, width = logits.shape
    if width < topk:"""
new = """    rows, width = logits.shape
    use_det = (
        logits.is_cuda
        and logits.is_contiguous()
        and logits.dtype in (torch.float32, torch.bfloat16)
        and __import__("os").environ.get("QSA_DET_TOPK", "1") == "1"
    )
    if use_det:
        return _qsa_det_topk_cuda(logits, starts, lengths, topk)
    if width < topk:"""
assert old in src
src = src.replace(old, new, 1)

open(P, "w").write(src)
py_compile.compile(P, doraise=True)
print("patched kernel.py ok")
