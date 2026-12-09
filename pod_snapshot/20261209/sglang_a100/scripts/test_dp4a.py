import time, sys, torch
sys.path.insert(0, "/opt/sglang_a100")
from moe_dp4a import moe_forward, ref_forward

torch.manual_seed(0)
E, I2, K, N, topk = 256, 1024, 2048, 2048, 8
dev = "cuda"

w13 = (torch.randint(0, 256, (E, I2, K), dtype=torch.uint8, device=dev).to(torch.int16) - 128).to(torch.int8)
w13s = (torch.rand(E, I2, device=dev, dtype=torch.float32) * 0.01 + 0.002).to(torch.bfloat16)
w2 = (torch.randint(0, 256, (E, N, K // 4), dtype=torch.uint8, device=dev).to(torch.int16) - 128).to(torch.int8)
w2s = (torch.rand(E, N, device=dev, dtype=torch.float32) * 0.01 + 0.002).to(torch.bfloat16)

for M in (1, 16):
    x = (torch.randn(M, K, device=dev) * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:topk] for _ in range(M)]).to(torch.int32)
    tw = torch.rand(M, topk, device=dev, dtype=torch.float32)
    tw = tw / tw.sum(-1, keepdim=True)

    out, bufs = moe_forward(x, w13, w13s, w2, w2s, ids, tw)
    ref = ref_forward(x, w13, w13s, w2, w2s, ids, tw)

    a = out.float().flatten()
    b = ref.float().flatten()
    cos = float(torch.dot(a, b) / (a.norm() * b.norm()))
    rel = float((a - b).norm() / b.norm())
    print(f"M={M}: cosine={cos:.6f} rel_err={rel:.5f} maxabs={float((a-b).abs().max()):.4f}")

    # determinism: run twice, compare bitwise
    o2, _ = moe_forward(x, w13, w13s, w2, w2s, ids, tw, bufs)
    print("  bitwise_same:", bool(torch.equal(out, o2)))

    # timing
    for _ in range(10):
        moe_forward(x, w13, w13s, w2, w2s, ids, tw, bufs)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    R = 50
    for _ in range(R):
        moe_forward(x, w13, w13s, w2, w2s, ids, tw, bufs)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / R
    print(f"  per-call {dt*1e6:.1f} us -> 56 layers {dt*56*1000:.2f} ms ; eff BW {1.41/ (dt*56):.0f} GB/s")

print("GPU", torch.cuda.get_device_name(0), torch.cuda.max_memory_allocated() / 2**30)
