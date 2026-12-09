import shutil, os, py_compile
P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/kernels/ops/gemm/hc_mix.py"
BAK="/data/control/hc_mix.py.bak.r3"
if not os.path.exists(BAK): shutil.copy(P,BAK)
s=open(P).read()
old="""    if _deterministic_inference():
        return False
    return (
        not _is_npu"""
new="""    import os as _os
    if _os.environ.get("QWEN4_DISABLE_FUSED_HC", "0") == "1":
        return False
    if _deterministic_inference():
        return False
    return (
        not _is_npu"""
assert old in s
s=s.replace(old,new,1); open(P,'w').write(s); py_compile.compile(P,doraise=True); print("hc patched")
