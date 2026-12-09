import ctypes, time, torch, os
torch.manual_seed(0)
dev = "cuda"
E, R13, K = 256, 1024, 2048
R2, I = 2048, 512
print("alloc", flush=True)
w13 = torch.randint(-127, 128, (E, R13, K), dtype=torch.int8, device=dev)
w2 = torch.randint(-127, 128, (E, R2, I), dtype=torch.int8, device=dev)
w13s = torch.ones((E, R13), dtype=torch.float32, device=dev)
w2s = torch.ones((E, R2), dtype=torch.float32, device=dev)
print("pack", flush=True)
from sglang.srt.models.qwen4_w4a8 import pack_int8_or_bf16_to_w4g64
w13u, g13, r13 = pack_int8_or_bf16_to_w4g64(w13, w13s)
w2u, g2, r2 = pack_int8_or_bf16_to_w4g64(w2, w2s)
torch.cuda.synchronize()
print("packed", w13u.shape, w2u.shape, flush=True)

v5 = ctypes.CDLL("/opt/qwen4_sm80_ops_v5.so")
v5.moe_w4a8_g64_smallm_forward.restype = ctypes.c_int
v5.moe_w4a8_g64_smallm_forward.argtypes = [ctypes.c_void_p]*11 + [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
v4 = ctypes.CDLL("/opt/qwen4_sm80_ops_v4.so")
v4.moe_dp4a_smallm_forward.restype = ctypes.c_int
v4.moe_dp4a_smallm_forward.argtypes = [ctypes.c_void_p]*13 + [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

def ptr(t): return ctypes.c_void_p(t.data_ptr())
def stream(): return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

for M in (1, 4, 16):
    x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
    ti = torch.randint(0, E, (M*8,), dtype=torch.int64, device=dev)
    tw = torch.rand((M*8,), dtype=torch.float32, device=dev)
    xq = torch.empty((M, K), dtype=torch.int8, device=dev)
    xs = torch.empty((M, K//64), dtype=torch.float32, device=dev)
    h = torch.empty((M*8, I), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, K), dtype=torch.bfloat16, device=dev)
    hq = torch.empty((M*8, I), dtype=torch.int8, device=dev)
    hs = torch.empty((M*8, I//64), dtype=torch.float32, device=dev)
    # warmup w4
    for _ in range(3):
        rc = v5.moe_w4a8_g64_smallm_forward(ptr(x), ptr(w13u), ptr(g13), ptr(w2u), ptr(g2), ptr(ti), ptr(tw), ptr(xq), ptr(xs), ptr(h), ptr(out), M, 1, 0, stream())
        assert rc == 0, rc
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record(); 
    for _ in range(50):
        v5.moe_w4a8_g64_smallm_forward(ptr(x), ptr(w13u), ptr(g13), ptr(w2u), ptr(g2), ptr(ti), ptr(tw), ptr(xq), ptr(xs), ptr(h), ptr(out), M, 1, 0, stream())
    ev1.record(); torch.cuda.synchronize()
    t_w4 = ev0.elapsed_time(ev1) / 50
    # warmup int8 v4
    for _ in range(3):
        rc = v4.moe_dp4a_smallm_forward(ptr(x), ptr(w13), ptr(w13s), ptr(w2), ptr(w2s), ptr(ti), ptr(tw), ptr(xq), ptr(xs), ptr(h), ptr(hq), ptr(hs), ptr(out), M, 1, 0, stream())
        assert rc == 0, rc
    torch.cuda.synchronize()
    ev0.record()
    for _ in range(50):
        v4.moe_dp4a_smallm_forward(ptr(x), ptr(w13), ptr(w13s), ptr(w2), ptr(w2s), ptr(ti), ptr(tw), ptr(xq), ptr(xs), ptr(h), ptr(hq), ptr(hs), ptr(out), M, 1, 0, stream())
    ev1.record(); torch.cuda.synchronize()
    t_i8 = ev0.elapsed_time(ev1) / 50
    print("M=%d W4=%.3f ms  INT8=%.3f ms  ratio=%.2f" % (M, t_w4, t_i8, t_w4/t_i8), flush=True)
