import time, sys, torch
sys.path.insert(0, "/opt/sglang_a100")
print("A: torch ok", flush=True)
from moe_dp4a import moe_forward, ref_forward
print("B: module ok", flush=True)
torch.manual_seed(0)
E, I2, K, N, topk = 256, 1024, 2048, 2048, 8
dev = "cuda"
w13 = (torch.randint(0, 256, (E, I2, K), dtype=torch.uint8, device=dev).to(torch.int16) - 128).to(torch.int8)
print("C: w13 ok", flush=True)
w13s = (torch.rand(E, I2, device=dev) * 0.01 + 0.002).to(torch.bfloat16)
w2 = (torch.randint(0, 256, (E, N, K // 4), dtype=torch.uint8, device=dev).to(torch.int16) - 128).to(torch.int8)
print("D: w2 ok", flush=True)
w2s = (torch.rand(E, N, device=dev) * 0.01 + 0.002).to(torch.bfloat16)
M = 1
x = (torch.randn(M, K, device=dev) * 0.5).to(torch.bfloat16)
ids = torch.randperm(E, device=dev)[:topk].reshape(1, topk).to(torch.int32)
tw = torch.rand(M, topk, device=dev); tw = tw / tw.sum(-1, keepdim=True)
print("E: inputs ok", flush=True)
out, bufs = moe_forward(x, w13, w13s, w2, w2s, ids, tw)
print("F: kernel ok", float(out.abs().mean()), flush=True)
o2, _ = moe_forward(x, w13, w13s, w2, w2s, ids, tw, bufs)
print("G: bitwise", bool(torch.equal(out, o2)), flush=True)
ref = ref_forward(x, w13, w13s, w2, w2s, ids, tw)
print("H: ref ok", flush=True)
a = out.float().flatten(); b = ref.float().flatten()
cos = float(torch.dot(a, b) / (a.norm() * b.norm()))
print(f"I: cosine={cos:.6f} rel={float((a-b).norm()/b.norm()):.5f}", flush=True)
for _ in range(5): moe_forward(x, w13, w13s, w2, w2s, ids, tw, bufs)
torch.cuda.synchronize()
t0 = time.perf_counter(); R = 30
for _ in range(R): moe_forward(x, w13, w13s, w2, w2s, ids, tw, bufs)
torch.cuda.synchronize(); dt = (time.perf_counter()-t0)/R
print(f"J: {dt*1e6:.1f} us/call -> 56L {dt*56*1000:.2f} ms, BW {1.41/(dt*56):.0f} GB/s", flush=True)
