import py_compile
P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_fast_int8.py"
s=open(P).read()
if "QWEN4_MM_GEMV" in s:
    print("already"); raise SystemExit
ANCHOR = '''def patch_lm_head():'''
NEW = '''_MM_PATCHED = False


def patch_mm_gemv():
    """Route M==1 BF16 matmuls (aten::mm) to our deterministic GEMV kernel.

    The QSA indexer path issues ~20 `torch.mm([1,2048] @ [2048,640])` per decode
    step; cuBLAS picks a 64x64 tile + split-K and costs ~35 us each.  Our kernel
    does it in ~9.6 us with a fixed reduction order (bitwise deterministic).
    """
    global _MM_PATCHED
    if _MM_PATCHED:
        return
    import os as _os
    if _os.environ.get("QWEN4_MM_GEMV", "1") != "1":
        return
    orig = torch.mm
    lib = _lib()
    lib.bf16_gemv_m1_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

    def mm_fast(a, b, *args, **kw):
        try:
            if (a.dim() == 2 and b.dim() == 2 and a.shape[0] == 1
                    and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
                    and a.is_cuda and a.is_contiguous() and b.is_contiguous()
                    and a.shape[1] == b.shape[0] and a.shape[1] % 8 == 0
                    and a.shape[1] <= 8192 and b.shape[1] <= 2048):
                out = torch.empty(b.shape[1], dtype=torch.bfloat16, device=a.device)
                rc = lib.bf16_gemv_m1_forward(a.data_ptr(), b.data_ptr(), out.data_ptr(),
                                              b.shape[1], a.shape[1],
                                              torch.cuda.current_stream().cuda_stream)
                if rc == 0:
                    return out.view(1, -1)
        except Exception:
            pass
        return orig(a, b, *args, **kw)

    torch.mm = mm_fast
    _MM_PATCHED = True
    logger.info("[fast_int8] torch.mm -> bf16_gemv_m1 patch installed")


def patch_lm_head():'''
assert ANCHOR in s
s = s.replace(ANCHOR, NEW, 1)
s = s.replace('''    if n:
        patch_linears()
        patch_lm_head()''','''    if n:
        patch_linears()
        patch_mm_gemv()
        patch_lm_head()''',1)
open(P,"w").write(s)
py_compile.compile(P,doraise=True)
print("mm patch installed")
