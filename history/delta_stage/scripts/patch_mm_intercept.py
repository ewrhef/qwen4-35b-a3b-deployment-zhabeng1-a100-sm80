import py_compile
P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_fast_int8.py"
s=open(P).read()
if "QWEN4_MM_GEMV" in s:
    print("already"); raise SystemExit
ANCHOR='''def _want(name, tier):'''
NEW='''_PATCHED_MM = False


def patch_mm():
    """Route 2-D bf16 [1,K]@[K,N] (N<=2048, K<=8192) through our deterministic GEMV."""
    global _PATCHED_MM
    if _PATCHED_MM:
        return
    import os as _os
    if _os.environ.get("QWEN4_MM_GEMV", "1") != "1":
        return
    import torch as _torch
    orig = _torch.mm

    def _mm(a, b, *args, **kwargs):
        try:
            if (
                a.dim() == 2 and b.dim() == 2
                and a.shape[0] == 1
                and a.dtype == _torch.bfloat16 and b.dtype == _torch.bfloat16
                and a.is_cuda and a.is_contiguous() and b.is_contiguous()
                and a.shape[1] == b.shape[0]
                and a.shape[1] % 8 == 0 and a.shape[1] <= 8192
                and b.shape[1] <= 2048
            ):
                out = _torch.empty(b.shape[1], dtype=_torch.bfloat16, device=a.device)
                rc = _lib().bf16_gemv_m1_forward(
                    a.data_ptr(), b.data_ptr(), out.data_ptr(),
                    b.shape[1], a.shape[1], _torch.cuda.current_stream().cuda_stream)
                if rc == 0:
                    return out.view(1, -1)
        except Exception:
            pass
        return orig(a, b, *args, **kwargs)

    _torch.mm = _mm
    _PATCHED_MM = True
    logger.info("[fast_int8] torch.mm GEMV interception installed")


def _want(name, tier):'''
assert ANCHOR in s
s = s.replace(ANCHOR, NEW, 1)

# set argtypes in _lib
OLD_LIB='''        lib.dense_dp4a_smallm_forward.restype = ctypes.c_int
        lib.dense_dp4a_smallm_forward_f32.restype = ctypes.c_int'''
NEW_LIB='''        lib.dense_dp4a_smallm_forward.restype = ctypes.c_int
        lib.dense_dp4a_smallm_forward_f32.restype = ctypes.c_int
        if hasattr(lib, "bf16_gemv_m1_forward"):
            lib.bf16_gemv_m1_forward.restype = ctypes.c_int
            lib.bf16_gemv_m1_forward.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p]'''
assert OLD_LIB in s
s = s.replace(OLD_LIB, NEW_LIB, 1)

# call patch_mm inside apply_all when n>0
OLD_CALL='''        patch_linears()
        patch_lm_head()'''
NEW_CALL='''        patch_linears()
        patch_lm_head()
        patch_mm()'''
assert OLD_CALL in s
s = s.replace(OLD_CALL, NEW_CALL, 1)
open(P,"w").write(s)
py_compile.compile(P,doraise=True)
print("mm interception installed")
