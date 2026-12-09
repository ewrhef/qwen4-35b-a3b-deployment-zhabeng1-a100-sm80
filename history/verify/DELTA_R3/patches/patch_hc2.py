P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/kernels/ops/gemm/hc_mix.py"
s=open(P).read()
old="""    out = _t.empty((rows, hs), dtype=hyper_input_normed.dtype, device=dev)"""
new="""    okey = (dev, hs, rows)
    out = _HC_OUT.get(okey)
    if out is None:
        out = _t.empty((rows, hs), dtype=hyper_input_normed.dtype, device=dev)
        _HC_OUT[okey] = out"""
assert old in s
s=s.replace(old,new,1)
s=s.replace("_HC_T2 = {}","_HC_T2 = {}\n_HC_OUT = {}\n_HC_STREAM = {}",1)
old2="""        ct.c_void_p(_t.cuda.current_stream(dev).cuda_stream))"""
new2="""        ct.c_void_p(_stream_of(dev)))"""
assert old2 in s
s=s.replace(old2,new2,1)
s=s.replace("""def _hc_smallm(hyper_input_normed, w_down, w_up, hc, hs):""","""def _stream_of(dev):
    import torch as _t
    s = _HC_STREAM.get(dev)
    if s is None:
        s = _t.cuda.current_stream(dev).cuda_stream
        _HC_STREAM[dev] = s
    return s


def _hc_smallm(hyper_input_normed, w_down, w_up, hc, hs):""")
open(P,'w').write(s)
import py_compile; py_compile.compile(P,doraise=True); print("prealloc ok")
