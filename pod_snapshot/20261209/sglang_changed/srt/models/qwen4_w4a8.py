"""Group-64 W4A8 packing for Qwen4 routed experts on SM80.

Weights stay in their checkpoint INT8 form on disk; at load time each expert
row is re-quantized to signed int4 with a per-64 BF16 group scale.  The packed
layout is byte-for-byte identical to dp4a_w4a8_16 in qwen4_sm80_ops_v5.cu.

Also owns the single 768 MiB INT8 prefill scratch used by M>32 prefill.
"""
import ctypes
import logging
import os
import threading

import torch

logger = logging.getLogger(__name__)
_LOCK = threading.Lock()
_SCRATCH = {}
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(os.environ.get("QWEN4_W4A8_SO", "/opt/qwen4_sm80_ops_v5.so"))
        lib.unpack_w4g64_to_i8row_forward.restype = ctypes.c_int
        lib.unpack_w4g64_to_i8row_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.moe_w4a8_g64_smallm_forward.restype = ctypes.c_int
        lib.moe_w4a8_g64_smallm_forward.argtypes = [ctypes.c_void_p] * 11 + [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        _LIB = lib
    return _LIB


def pack_int8_or_bf16_to_w4g64(w_tensor: torch.Tensor, w_row_scale: torch.Tensor = None):
    """Pack [E, R, K] int8 or bf16 into the v5 uint2 layout.

    Returns (w_u4 [E,R,K//2] uint8, gscale [E,R,K//64] bf16,
             new_row_scale [E,R,1] bf16).
    """
    E, R, K = w_tensor.shape
    assert K % 64 == 0, K
    dev = w_tensor.device
    w_u4 = torch.empty((E, R, K // 2), dtype=torch.uint8, device=dev)
    gscale = torch.empty((E, R, K // 64), dtype=torch.bfloat16, device=dev)
    for e0 in range(0, E, 16):
        e1 = min(E, e0 + 16)
        wf = w_tensor[e0:e1].float()
        if w_row_scale is not None:
            rs = w_row_scale[e0:e1].reshape(e1 - e0, R, 1).float()
            wf = wf * rs
        wg = wf.view(e1 - e0, R, K // 64, 64)
        amax = wg.abs().amax(dim=-1, keepdim=True)
        best_gs, best_err = None, None
        for clip in (1.0, 0.96, 0.92):
            gs_try = ((amax * clip) / 7.0).clamp(min=1e-8)
            q_try = torch.round(wg / gs_try).clamp(-8, 7)
            err = (wg - q_try * gs_try).square().mean(dim=-1, keepdim=True)
            if best_err is None:
                best_gs, best_err = gs_try, err
            else:
                m = err < best_err
                best_gs = torch.where(m, gs_try, best_gs)
                best_err = torch.minimum(best_err, err)
        q_s4 = torch.round(wg / best_gs).clamp(-8, 7).to(torch.int16)
        u = (q_s4 + 8).to(torch.uint8).view(e1 - e0, R, K // 16, 16)
        b0_3 = (u[..., 0:4] & 0x0F) | ((u[..., 4:8] & 0x0F) << 4)
        b4_7 = (u[..., 8:12] & 0x0F) | ((u[..., 12:16] & 0x0F) << 4)
        w_u4[e0:e1] = torch.cat([b0_3, b4_7], dim=-1).reshape(e1 - e0, R, K // 2)
        gscale[e0:e1] = best_gs.squeeze(-1).to(torch.bfloat16)
    new_rs = (gscale.float().amax(dim=-1, keepdim=True) * (8.0 / 127.0)).clamp(min=1e-8).to(torch.bfloat16)
    return w_u4, gscale, new_rs


def get_prefill_scratch(device, E, R13, K, R2, I):
    key = (str(device), int(E), int(R13), int(K), int(R2), int(I))
    with _LOCK:
        buf = _SCRATCH.get(key)
        if buf is None:
            buf = {
                "w13": torch.empty((E, R13, K), dtype=torch.int8, device=device),
                "w2": torch.empty((E, R2, I), dtype=torch.int8, device=device),
                "w13_scale": torch.empty((E, R13, 1), dtype=torch.float32, device=device),
                "w2_scale": torch.empty((E, R2, 1), dtype=torch.float32, device=device),
            }
            _SCRATCH[key] = buf
            logger.info("[w4a8] prefill scratch %.1f MiB", sum(v.numel() * v.element_size() for v in buf.values()) / 2**20)
        return buf


def unpack_layer(layer, scratch):
    lib = _lib()
    st = torch.cuda.current_stream(layer.w13_u4.device).cuda_stream
    E13, R13, K2 = layer.w13_u4.shape
    E2, R2, I2 = layer.w2_u4.shape
    assert K2 * 2 == scratch["w13"].shape[2]
    assert I2 * 2 == scratch["w2"].shape[2]
    rc1 = lib.unpack_w4g64_to_i8row_forward(
        ctypes.c_void_p(layer.w13_u4.data_ptr()),
        ctypes.c_void_p(layer.w13_gs.data_ptr()),
        ctypes.c_void_p(layer.w13_rs.data_ptr()),
        ctypes.c_void_p(scratch["w13"].data_ptr()),
        E13 * R13, K2 * 2, ctypes.c_void_p(st))
    rc2 = lib.unpack_w4g64_to_i8row_forward(
        ctypes.c_void_p(layer.w2_u4.data_ptr()),
        ctypes.c_void_p(layer.w2_gs.data_ptr()),
        ctypes.c_void_p(layer.w2_rs.data_ptr()),
        ctypes.c_void_p(scratch["w2"].data_ptr()),
        E2 * R2, I2 * 2, ctypes.c_void_p(st))
    scratch["w13_scale"].copy_(layer.w13_rs.float())
    scratch["w2_scale"].copy_(layer.w2_rs.float())
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError("unpack_w4g64 rc=%d/%d" % (rc1, rc2))
    return scratch
