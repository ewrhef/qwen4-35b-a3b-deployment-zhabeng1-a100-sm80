import py_compile, shutil, sys
P = "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/hyperconnection.py"
s = open(P).read()
if "_qwen4_hc_combine" in s:
    print("already patched"); sys.exit(0)
shutil.copy(P, "/data/control/hyperconnection.py.bak.hccomb")

HELPER = '''from sglang.srt.utils import is_npu

def _qwen4_hc_combine_fast_enabled():
    import os as _os
    return _os.environ.get("QWEN4_HC_COMBINE_FAST", "1") == "1"


_QWEN4_HCC_LIB = None


def _qwen4_hc_combine(block_output, residual, normed, inject_w):
    import ctypes as _ct
    import os as _os
    global _QWEN4_HCC_LIB
    if _QWEN4_HCC_LIB is None:
        lib = _ct.CDLL(_os.environ.get("QWEN4_OPS_SO", "/opt/qwen4_sm80_ops_v4.so"))
        lib.hc_combine_forward.restype = _ct.c_int
        _QWEN4_HCC_LIB = (lib, _ct)
    lib, ct = _QWEN4_HCC_LIB
    out = torch.empty_like(residual)
    rc = lib.hc_combine_forward(
        ct.c_void_p(block_output.data_ptr()),
        ct.c_void_p(residual.data_ptr()),
        ct.c_void_p(normed.data_ptr()),
        ct.c_void_p(inject_w.data_ptr()),
        ct.c_void_p(out.data_ptr()),
        int(block_output.shape[0]),
        ct.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError("hc_combine_forward rc=%d" % rc)
    return out
'''
assert "from sglang.srt.utils import is_npu" in s
s = s.replace("from sglang.srt.utils import is_npu", HELPER, 1)

OLD = '''        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if _is_npu:'''
NEW = '''        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if (
            _qwen4_hc_combine_fast_enabled()
            and block_output.is_cuda
            and block_output.dtype == torch.bfloat16
            and 1 <= block_output.shape[0] <= 8
            and self.hc_count == 4
            and self.hidden_size == 2048
            and hyper_input.dtype == torch.bfloat16
            and hyper_input_normed.dtype == torch.bfloat16
            and self.block_inject_weight.weight.dtype == torch.bfloat16
            and block_output.is_contiguous()
            and hyper_input.is_contiguous()
            and hyper_input_normed.is_contiguous()
            and self.block_inject_weight.weight.is_contiguous()
        ):
            return _qwen4_hc_combine(
                block_output, hyper_input, hyper_input_normed,
                self.block_inject_weight.weight,
            )

        if _is_npu:'''
assert OLD in s
s = s.replace(OLD, NEW, 1)
open(P, "w").write(s)
py_compile.compile(P, doraise=True)
print("patched OK")
