import os, torch
os.environ["QSA_TOPK_TORCH_MAX_ROWS"]="8192"
import sglang.srt.layers.attention.qsa.kernel as K

torch.manual_seed(3)
rows, L, topk = 6, 5000, 2048
for dt in (torch.float32, torch.bfloat16):
    lg = torch.randn(rows, L, device="cuda", dtype=dt)
    starts = torch.tensor([0, 137, 400, 900, 2000, 3500], device="cuda", dtype=torch.int32)
    lens = torch.tensor([L-50, L-137, L-400, L-900, L-2100, L-3500], device="cuda", dtype=torch.int32)
    os.environ["QSA_DET_TOPK"]="1"
    a = K._qsa_topk_torch(lg, starts, lens, topk)
    os.environ["QSA_DET_TOPK"]="0"
    b = K._qsa_topk_torch(lg, starts, lens, topk)
    torch.cuda.synchronize()
    print(dt, "equal:", bool(torch.equal(a,b)), "neg1:", int((a<0).sum()), int((b<0).sum()),
          "shape", tuple(a.shape), a.dtype)
    # timing
    os.environ["QSA_DET_TOPK"]="1"
    torch.cuda.synchronize(); t0=__import__("time").perf_counter()
    for _ in range(20): K._qsa_topk_torch(lg, starts, lens, topk)
    torch.cuda.synchronize(); t1=__import__("time").perf_counter()
    os.environ["QSA_DET_TOPK"]="0"
    torch.cuda.synchronize(); t2=__import__("time").perf_counter()
    for _ in range(20): K._qsa_topk_torch(lg, starts, lens, topk)
    torch.cuda.synchronize(); t3=__import__("time").perf_counter()
    print("  det %.3f ms | torch %.3f ms" % ((t1-t0)/20*1e3, (t3-t2)/20*1e3))
