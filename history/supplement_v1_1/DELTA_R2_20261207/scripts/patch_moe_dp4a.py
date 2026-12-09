import shutil, os, sys

P = "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/quantization/w8a8_int8.py"
BAK = "/data/control/w8a8_int8.py.bak.dp4a"
if not os.path.exists(BAK):
    shutil.copy2(P, BAK)

src = open(P, encoding="utf-8").read()

HELPERS = '''
    # ---- A100 SM80 __dp4a M=1 deterministic fast path (qwen4_sm80_ops.so) ----
    def _dp4a_lib(self):
        import ctypes
        lib = getattr(self, "_dp4a_so", None)
        if lib is None:
            lib = ctypes.CDLL("/opt/qwen4_sm80_ops.so")
            lib.moe_dp4a_m1_forward.restype = ctypes.c_int
            lib.moe_dp4a_m1_forward.argtypes = [ctypes.c_void_p] * 12
            self._dp4a_so = lib
        return lib

    def _dp4a_buffers(self, layer, device):
        import torch
        buf = getattr(layer, "_dp4a_buf", None)
        if buf is None:
            buf = {
                "h": torch.empty((8, 512), dtype=torch.bfloat16, device=device),
                "hq": torch.empty((8, 512), dtype=torch.int8, device=device),
                "hs": torch.empty((8,), dtype=torch.float32, device=device),
                "out": torch.empty((2048,), dtype=torch.bfloat16, device=device),
                "w13s": layer.w13_weight_scale.reshape(-1).to(torch.bfloat16).contiguous(),
                "w2s": layer.w2_weight_scale.reshape(-1).to(torch.bfloat16).contiguous(),
            }
            layer._dp4a_buf = buf
        return buf

    def _apply_dp4a_m1(self, layer, x, topk_output):
        import ctypes, torch, os
        tw = topk_output.topk_weights.reshape(-1)[:8].to(torch.float32).contiguous()
        ti = topk_output.topk_ids.reshape(-1)[:8].to(torch.int32).contiguous()
        buf = self._dp4a_buffers(layer, x.device)
        lib = self._dp4a_lib()
        xc = x.reshape(-1)[:2048].to(torch.bfloat16).contiguous()
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.moe_dp4a_m1_forward(
            ctypes.c_void_p(xc.data_ptr()), ctypes.c_void_p(layer.w13_weight.data_ptr()),
            ctypes.c_void_p(buf["w13s"].data_ptr()), ctypes.c_void_p(layer.w2_weight.data_ptr()),
            ctypes.c_void_p(buf["w2s"].data_ptr()), ctypes.c_void_p(ti.data_ptr()),
            ctypes.c_void_p(tw.data_ptr()), ctypes.c_void_p(buf["h"].data_ptr()),
            ctypes.c_void_p(buf["hq"].data_ptr()), ctypes.c_void_p(buf["hs"].data_ptr()),
            ctypes.c_void_p(buf["out"].data_ptr()), ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError("moe_dp4a_m1_forward rc=%d" % rc)
        return buf["out"].reshape(1, -1)

'''

DISPATCH = '''        import os as _os
        if (
            x.shape[0] == 1
            and _os.environ.get("MOE_DP4A_M1", "0") == "1"
            and not self.moe_runner_config.apply_router_weight_on_input
            and float(getattr(self.moe_runner_config, "routed_scaling_factor", 1.0)) == 1.0
        ):
            out_dp = self._apply_dp4a_m1(layer, x, topk_output)
            if _os.environ.get("MOE_DP4A_CHECK", "0") == "1":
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

'''

anchor_apply = "    def apply(\n        self,\n        layer: torch.nn.Module,\n        dispatch_output: StandardDispatchOutput,\n    ) -> torch.Tensor:"
assert anchor_apply in src, "apply anchor not found"
src = src.replace(anchor_apply, HELPERS + anchor_apply, 1)

anchor_body = "        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput\n\n        x = dispatch_output.hidden_states\n        topk_output = dispatch_output.topk_output\n"
assert anchor_body in src, "body anchor not found"
src = src.replace(anchor_body, anchor_body + "\n" + DISPATCH, 1)

open(P, "w", encoding="utf-8").write(src)
print("patched w8a8_int8.py")

import py_compile
py_compile.compile(P, doraise=True)
print("py_compile ok")
