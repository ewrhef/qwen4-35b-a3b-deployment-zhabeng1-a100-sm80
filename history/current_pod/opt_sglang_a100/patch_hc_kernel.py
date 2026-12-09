import shutil, os, py_compile
P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/kernels/ops/gemm/hc_mix.py"
BAK="/data/control/hc_mix.py.bak.r3k"
if not os.path.exists(BAK): shutil.copy(P,BAK)
s=open(P).read()
old="""def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape"""
assert old in s
new="""_HC_LIB = None
_HC_T2 = {}


def _hc_lib():
    global _HC_LIB
    if _HC_LIB is None:
        import ctypes as _ct
        lib = _ct.CDLL(os.environ.get("QWEN4_HC_SO", "/opt/qwen4_sm80_ops_v4.so"))
        lib.hc_mix_forward.restype = _ct.c_int
        _HC_LIB = (lib, _ct)
    return _HC_LIB


def _hc_smallm(hyper_input_normed, w_down, w_up, hc, hs):
    import torch as _t
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    lib, ct = _hc_lib()
    dev = hyper_input_normed.device
    key = (dev, lowrank)
    t2 = _HC_T2.get(key)
    if t2 is None:
        t2 = _t.empty((8, lowrank), dtype=_t.float32, device=dev)
        _HC_T2[key] = t2
    out = _t.empty((rows, hs), dtype=hyper_input_normed.dtype, device=dev)
    rc = lib.hc_mix_forward(
        ct.c_void_p(hyper_input_normed.data_ptr()),
        ct.c_void_p(w_down.data_ptr()),
        ct.c_void_p(w_up.data_ptr()),
        ct.c_void_p(out.data_ptr()),
        ct.c_void_p(t2.data_ptr()),
        int(rows), int(hc), int(hs), int(lowrank), int(k),
        ct.c_void_p(_t.cuda.current_stream(dev).cuda_stream))
    if rc != 0:
        raise RuntimeError("hc_mix_forward rc=%d" % rc)
    return out


def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    if (
        os.environ.get("QWEN4_HC_SMALLM", "1") == "1"
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype == torch.bfloat16
        and rows <= 8
        and k % 2048 == 0
    ):
        return _hc_smallm(hyper_input_normed, w_down, w_up, hc, hs)"""
s=s.replace(old,new,1)
open(P,'w').write(s); py_compile.compile(P,doraise=True); print("hc kernel wired")
