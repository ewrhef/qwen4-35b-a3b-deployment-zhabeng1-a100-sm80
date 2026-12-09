import shutil, os, py_compile

P = "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/quantization/w8a8_int8.py"
BAK = "/data/control/w8a8_int8.py.bak.v3smallm"
if not os.path.exists(BAK):
    shutil.copy(P, BAK)
src = open(P).read()

start_mark = "    # ---- A100 SM80 __dp4a M=1 deterministic fast path (qwen4_sm80_ops.so) ----"
assert start_mark in src
i0 = src.index(start_mark)
i1 = src.index("    def apply(", i0)
new_helpers = '''    # ---- A100 SM80 __dp4a v3 small-M (1..8) fast path (qwen4_sm80_ops_v4.so) ----
    def _v3_lib(self):
        import ctypes
        lib = getattr(self, "_v3_so", None)
        if lib is None:
            lib = ctypes.CDLL("/opt/qwen4_sm80_ops_v4.so")
            lib.moe_dp4a_smallm_forward.restype = ctypes.c_int
            self._v3_so = lib
        return lib

    def _v3_buffers(self, layer, device):
        import torch
        buf = getattr(layer, "_v3_buf", None)
        if buf is None:
            buf = {
                "xq": torch.empty((8, 2048), dtype=torch.int8, device=device),
                "xs": torch.empty((8, 32), dtype=torch.float32, device=device),
                "h": torch.empty((64, 512), dtype=torch.bfloat16, device=device),
                "hq": torch.empty((64, 512), dtype=torch.int8, device=device),
                "hs": torch.empty((64, 8), dtype=torch.float32, device=device),
                "out": torch.empty((8, 2048), dtype=torch.bfloat16, device=device),
                "w13s": layer.w13_weight_scale.reshape(-1).to(torch.float32).contiguous(),
                "w2s": layer.w2_weight_scale.reshape(-1).to(torch.float32).contiguous(),
            }
            layer._v3_buf = buf
        return buf

    def _apply_v3(self, layer, x, topk_output):
        import ctypes, torch
        M = int(x.shape[0])
        ti = topk_output.topk_ids
        tw = topk_output.topk_weights
        if ti.dim() > 1:
            ti = ti.reshape(-1)
        if tw.dim() > 1:
            tw = tw.reshape(-1)
        ids_i64 = ti.dtype == torch.int64
        tw_bf16 = tw.dtype == torch.bfloat16
        if not ti.is_contiguous():
            ti = ti.contiguous()
        if not tw.is_contiguous():
            tw = tw.contiguous()
        buf = self._v3_buffers(layer, x.device)
        lib = self._v3_lib()
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.moe_dp4a_smallm_forward(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(layer.w13_weight.data_ptr()),
            ctypes.c_void_p(buf["w13s"].data_ptr()),
            ctypes.c_void_p(layer.w2_weight.data_ptr()),
            ctypes.c_void_p(buf["w2s"].data_ptr()),
            ctypes.c_void_p(ti.data_ptr()), ctypes.c_void_p(tw.data_ptr()),
            ctypes.c_void_p(buf["xq"].data_ptr()), ctypes.c_void_p(buf["xs"].data_ptr()),
            ctypes.c_void_p(buf["h"].data_ptr()), ctypes.c_void_p(buf["hq"].data_ptr()),
            ctypes.c_void_p(buf["hs"].data_ptr()), ctypes.c_void_p(buf["out"].data_ptr()),
            M, int(ids_i64), int(tw_bf16), ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError("moe_dp4a_smallm_forward rc=%d" % rc)
        return buf["out"][:M]

'''
src = src[:i0] + new_helpers + src[i1:]

old_cond = """        import os as _os
        if (
            x.shape[0] == 1
            and _os.environ.get("MOE_DP4A_M1", "0") == "1"
            and not self.moe_runner_config.apply_router_weight_on_input
            and float(getattr(self.moe_runner_config, "routed_scaling_factor", 1.0) or 1.0) == 1.0
        ):
            out_dp = self._apply_dp4a_m1(layer, x, topk_output)
            import torch as _t
            if _os.environ.get("MOE_DP4A_CHECK", "0") == "1" and not _t.cuda.is_current_stream_capturing():
                try:
                    import torch as _t
                    ref = self.runner.run(dispatch_output, self.get_triton_quant_info(layer)).hidden_states
                    cos = _t.nn.functional.cosine_similarity(out_dp.float().flatten(), ref.float().flatten(), dim=0).item()
                    md = (out_dp.float() - ref.float()).abs().max().item()
                    with open("/data/logs/dp4a_check.log", "a") as fh:
                        fh.write("layer=%s cos=%.6f maxdiff=%.5f\\n" % (getattr(layer, "layer_id", "?"), cos, md))
                except Exception as e:
                    with open("/data/logs/dp4a_check.log", "a") as fh:
                        fh.write("check-fail %s\\n" % e)
            from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput as _SCI
            return _SCI(hidden_states=out_dp)
"""
assert old_cond in src, "old cond not found"
new_cond = """        import os as _os
        if (
            1 <= x.shape[0] <= 8
            and _os.environ.get("MOE_DP4A_M1", "0") == "1"
            and not self.moe_runner_config.apply_router_weight_on_input
            and float(getattr(self.moe_runner_config, "routed_scaling_factor", 1.0) or 1.0) == 1.0
        ):
            import torch as _t
            xb = x if x.dtype == _t.bfloat16 else x.to(_t.bfloat16)
            if not xb.is_contiguous():
                xb = xb.contiguous()
            out_dp = self._apply_v3(layer, xb, topk_output)
            if _os.environ.get("MOE_DP4A_CHECK", "0") == "1" and not _t.cuda.is_current_stream_capturing():
                try:
                    ref = self.runner.run(dispatch_output, self.get_triton_quant_info(layer)).hidden_states
                    cos = _t.nn.functional.cosine_similarity(out_dp.float().flatten(), ref.float().flatten(), dim=0).item()
                    md = (out_dp.float() - ref.float()).abs().max().item()
                    with open("/data/logs/dp4a_check.log", "a") as fh:
                        fh.write("layer=%s M=%d cos=%.6f maxdiff=%.5f\\n" % (getattr(layer, "layer_id", "?"), x.shape[0], cos, md))
                except Exception as e:
                    with open("/data/logs/dp4a_check.log", "a") as fh:
                        fh.write("check-fail %s\\n" % e)
            return StandardCombineInput(hidden_states=out_dp)
"""
src = src.replace(old_cond, new_cond, 1)
open(P, "w").write(src)
py_compile.compile(P, doraise=True)
print("patched w8a8_int8 small-M ok")
