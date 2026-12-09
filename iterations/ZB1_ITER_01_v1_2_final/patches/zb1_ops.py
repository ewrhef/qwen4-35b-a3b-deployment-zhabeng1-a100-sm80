"""ZB1 运行时胶水（安装到 sglang/srt/zb1_ops.py）。所有功能默认关闭，仅由环境变量开启：
  MOE_DP4A_M1=1        W8A8 MoE 小 M（≤MOE_DP4A_MAX_M，默认 16）走 zb1 dp4a kernel
  QWEN4_HC_V2=1        HC mix（行数 ≤QWEN4_HC2_MAX_M，默认 16）走 zb1 hc2 kernel
  QWEN4_ZB1_HUMMING=1  MoE 走 Humming（qwen4_humming_moe），加载后预打包
生效时向日志打印一次 “[ZB1-ACTIVE] <名>”。kernel 内部任何错误都直接抛出（不静默回退，避免“看着开了其实没跑”）。"""
import os
import torch

_SO = os.environ.get("ZB1_OPS_SO", "/data/zb1/ext/zb1_ops.so")
_OPS = None
_SAID = set()
MAXM = 16


def _ops():
    global _OPS
    if _OPS is None:
        torch.ops.load_library(_SO)
        _OPS = torch.ops.zb1
    return _OPS


def _active(name, extra=""):
    if name not in _SAID:
        _SAID.add(name)
        print(f"[ZB1-ACTIVE] {name} {extra}".rstrip(), flush=True)


def _capturing():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


# ------------------------------------------------------------------ HC2
_HC2 = {}


def _hc2_bufs(dev, LR):
    key = (dev.index, LR)
    b = _HC2.get(key)
    if b is None:
        if _capturing():
            return None  # 缓冲必须在 capture 之前（warmup）分配
        b = (torch.empty(8 * MAXM * LR, dtype=torch.float32, device=dev),
             torch.zeros(LR // 8, dtype=torch.int32, device=dev),
             torch.empty(MAXM * LR, dtype=torch.float32, device=dev))
        _HC2[key] = b
    return b


def wrap_fused_hc_mix(orig):
    if os.environ.get("QWEN4_HC_V2", "0") != "1":
        return orig
    _ops()  # 早失败：.so 缺失时启动就报错
    maxm = min(MAXM, int(os.environ.get("QWEN4_HC2_MAX_M", "16")))
    stat = {"hit": 0, "miss": 0}

    def fused_hc_mix(hyper_input_normed, w_down, w_up, hc, hs):
        x = hyper_input_normed
        rows = x.shape[0] if x.dim() == 2 else -1
        if (1 <= rows <= maxm and hc == 4 and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
                and w_down.dtype == torch.bfloat16 and w_up.dtype == torch.bfloat16
                and w_down.is_contiguous() and w_up.is_contiguous() and w_down.shape[0] == 256
                and x.shape[1] == hc * hs and x.shape[1] % 2048 == 0 and hs % 8 == 0
                and w_up.shape[0] == x.shape[1] and w_up.shape[1] == 256 and w_down.shape[1] == x.shape[1]):
            b = _hc2_bufs(x.device, 256)
            if b is not None:
                out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
                _ops().hc2_mix(x, w_down, w_up, b[0], b[1], b[2], out, hc, hs)
                stat["hit"] += 1
                _active("hc2", f"rows<={maxm}")
                return out
        stat["miss"] += 1
        return orig(hyper_input_normed, w_down, w_up, hc, hs)

    fused_hc_mix._zb1_orig = orig
    fused_hc_mix._zb1_stat = stat
    return fused_hc_mix


# ------------------------------------------------------------------ MoE dp4a + Humming
_DP = {}


def _dp_bufs(dev, K, I, create=True):
    key = (dev.index, K, I)
    b = _DP.get(key)
    if b is None and create:
        P = MAXM * 8
        b = {"xq": torch.empty(MAXM * K, dtype=torch.int8, device=dev),
             "xs": torch.empty(MAXM, dtype=torch.float32, device=dev),
             "meta": torch.zeros(4, dtype=torch.int32, device=dev),
             "act_exp": torch.empty(P, dtype=torch.int32, device=dev),
             "act_cnt": torch.empty(P, dtype=torch.int32, device=dev),
             "pairs": torch.empty(P * 16, dtype=torch.int32, device=dev),
             "h": torch.empty(P * I, dtype=torch.bfloat16, device=dev)}
        _DP[key] = b
    return b


def _scales_f32(layer):
    c = getattr(layer, "_zb1_scales", None)
    s13, s2 = layer.w13_weight_scale, layer.w2_weight_scale
    if c is not None and c[0] is s13 and c[1] is s2:
        return c[2], c[3]
    f13 = s13.data.reshape(-1)
    f2 = s2.data.reshape(-1)
    if f13.dtype != torch.float32 or not f13.is_contiguous():
        f13 = f13.float().contiguous()
    if f2.dtype != torch.float32 or not f2.is_contiguous():
        f2 = f2.float().contiguous()
    layer._zb1_scales = (s13, s2, f13, f2)
    return f13, f2


def _dp4a_buffers(self, layer, device):
    w13 = layer.w13_weight
    K, I = int(w13.shape[2]), int(w13.shape[1]) // 2
    _dp_bufs(w13.device, K, I)
    _scales_f32(layer)
    _ops()


def _dp4a_ok(self, layer, x, topk_output):
    cfg = self.moe_runner_config
    if getattr(cfg, "apply_router_weight_on_input", False):
        return False
    if float(getattr(cfg, "routed_scaling_factor", 1.0) or 1.0) != 1.0:
        return False
    if str(getattr(cfg, "activation", "silu") or "silu").lower() != "silu":
        return False
    if getattr(cfg, "gemm1_alpha", None) is not None or getattr(cfg, "gemm1_clamp_limit", None) is not None:
        return False
    if getattr(layer, "_w4a8_packed", False) or getattr(layer, "_q4_humming_owns_weights", False):
        return False
    w13 = getattr(layer, "w13_weight", None)
    if w13 is None or w13.dtype != torch.int8 or w13.dim() != 3 or layer.w2_weight.dtype != torch.int8:
        return False
    K, I, E = int(w13.shape[2]), int(w13.shape[1]) // 2, int(w13.shape[0])
    if x.dim() != 2 or x.shape[1] != K or K % 2048 or K > 2944 or I % 256 or I > 1024 or E > 256:
        return False
    ids = getattr(topk_output, "topk_ids", None)
    if ids is None or getattr(topk_output, "topk_weights", None) is None:
        return False
    return ids.dim() == 2 and ids.shape[1] <= 8 and ids.shape[0] == x.shape[0]


def _apply_v3(self, layer, x, topk_output):
    if not _dp4a_ok(self, layer, x, topk_output):
        raise RuntimeError("[ZB1-DP4A] FALLBACK: dp4a called with unsupported config/shape")
    w13, w2 = layer.w13_weight, layer.w2_weight
    K, I = int(w13.shape[2]), int(w13.shape[1]) // 2
    b = _dp_bufs(w13.device, K, I, create=not _capturing())
    if b is None:
        raise RuntimeError("[ZB1-DP4A] buffers missing during capture (prealloc not run)")
    xb = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
    ids = topk_output.topk_ids
    ids = ids if (ids.dtype == torch.int32 and ids.is_contiguous()) else ids.to(torch.int32).contiguous()
    tw = topk_output.topk_weights
    tw = tw if (tw.dtype == torch.float32 and tw.is_contiguous()) else tw.float().contiguous()
    f13, f2 = _scales_f32(layer)
    out = torch.empty((xb.shape[0], int(w2.shape[1])), dtype=torch.bfloat16, device=xb.device)
    _ops().moe_smallm(xb, w13, f13, w2, f2, ids, tw, b["xq"], b["xs"], b["meta"], b["act_exp"], b["act_cnt"],
                      b["pairs"], b["h"], out)
    _active("dp4a", f"M<={MAXM}")
    return out if x.dtype == torch.bfloat16 else out.to(x.dtype)


def patch_w8a8_moe(cls):
    if getattr(cls, "_zb1_patched", False):
        return
    cls._zb1_patched = True
    dp4a = os.environ.get("MOE_DP4A_M1", "0") == "1"
    hum = os.environ.get("QWEN4_ZB1_HUMMING", "0") == "1"
    maxm = min(MAXM, int(os.environ.get("MOE_DP4A_MAX_M", "16")))
    cls._dp4a_buffers = _dp4a_buffers
    cls._apply_v3 = _apply_v3
    if not (dp4a or hum):
        return
    if dp4a:
        _ops()
    orig_pw, orig_apply = cls.process_weights_after_loading, cls.apply

    def process_weights_after_loading(self, layer):
        orig_pw(self, layer)
        if hum:
            from sglang.srt.models.qwen4_humming_moe import maybe_prepare_humming_layer
            ok = maybe_prepare_humming_layer(layer, getattr(self, "moe_runner_config", None))
            _active("humming-prepared", f"first_layer_ready={bool(ok)}")
        if dp4a and getattr(layer, "w13_weight", None) is not None and layer.w13_weight.dtype == torch.int8:
            _dp4a_buffers(self, layer, layer.w13_weight.device)

    def apply(self, layer, dispatch_output):
        if hum and getattr(layer, "_q4_humming_ready", False):
            from sglang.srt.models.qwen4_humming_moe import run_humming_moe
            r = run_humming_moe(layer, dispatch_output, self.moe_runner_config)
            if r is not None:
                _active("humming")
                return r
        x = dispatch_output.hidden_states
        if dp4a and 1 <= x.shape[0] <= maxm and x.is_cuda:
            if _dp4a_ok(self, layer, x, dispatch_output.topk_output):
                from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
                return StandardCombineInput(hidden_states=_apply_v3(self, layer, x, dispatch_output.topk_output))
            if x.shape[0] <= 8:
                # 原版 apply 在 M<=8 且 MOE_DP4A_M1=1 时会直接进它自己的 dp4a 分支；条件不满足时临时关掉，走原版 Triton 路径
                os.environ["MOE_DP4A_M1"] = "0"
                try:
                    return orig_apply(self, layer, dispatch_output)
                finally:
                    os.environ["MOE_DP4A_M1"] = "1"
        return orig_apply(self, layer, dispatch_output)

    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply = apply
