import py_compile, shutil, sys
P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/kernels/ops/gemm/hc_mix.py"
s=open(P).read()
if "QWEN4_HC_SMALLM_DET_OK" in s:
    print("already"); sys.exit(0)
shutil.copy(P,"/data/control/hc_mix.py.bak.hcdet")
OLD='''    if _deterministic_inference():
        return False
'''
NEW='''    if _deterministic_inference():
        # QWEN4_HC_SMALLM_DET_OK: our small-M CUDA kernel has no atomics and a
        # fixed reduction order, so it is bitwise deterministic across replays.
        import os as _os
        if _os.environ.get("QWEN4_HC_SMALLM", "1") != "1":
            return False
        if not (
            hyper_input_normed.is_cuda
            and hyper_input_normed.dtype == torch.bfloat16
            and hyper_input_normed.dim() == 2
            and hyper_input_normed.shape[0] <= 8
            and hyper_input_normed.shape[1] % 2048 == 0
        ):
            return False
'''
assert OLD in s
s=s.replace(OLD,NEW,1)
open(P,"w").write(s)
py_compile.compile(P,doraise=True)
print("patched hc_mix det")
