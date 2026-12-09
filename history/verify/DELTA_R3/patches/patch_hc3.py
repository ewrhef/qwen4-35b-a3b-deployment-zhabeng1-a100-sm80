P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/kernels/ops/gemm/hc_mix.py"
s=open(P).read()
s=s.replace("""    rc = lib.hc_mix_forward(""","""    import time as _tm
    _t0 = _tm.perf_counter()
    rc = lib.hc_mix_forward(""",1)
s=s.replace("""    if rc != 0:
        raise RuntimeError("hc_mix_forward rc=%d" % rc)
    return out""","""    _dt = _tm.perf_counter() - _t0
    _P["n"] += 1
    _P["s"] += _dt
    if _P["n"] % 500 == 0:
        import logging
        logging.getLogger(__name__).info("[hc] calls=%d avg=%.1f us rows=%d", _P["n"], _P["s"] / _P["n"] * 1e6, rows)
    if rc != 0:
        raise RuntimeError("hc_mix_forward rc=%d" % rc)
    return out""",1)
s=s.replace("_HC_STREAM = {}","_HC_STREAM = {}\n_P = {\"n\": 0, \"s\": 0.0}",1)
open(P,'w').write(s)
import py_compile; py_compile.compile(P,doraise=True); print("prof ok")
