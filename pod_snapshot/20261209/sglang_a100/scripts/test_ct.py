import sys, time, torch
sys.path.insert(0,"/opt/sglang_a100")
from moe_ct import moe_forward, ref_forward
print("A import ok", flush=True)
E,I2,K,N,topk=256,1024,2048,2048,8
dev="cuda"
w13=(torch.randint(0,256,(E,I2,K),dtype=torch.uint8,device=dev).to(torch.int16)-128).to(torch.int8)
w13s=(torch.rand(E,I2,device=dev)*0.01+0.002).to(torch.bfloat16)
w2=(torch.randint(0,256,(E,N,K//4),dtype=torch.uint8,device=dev).to(torch.int16)-128).to(torch.int8)
w2s=(torch.rand(E,N,device=dev)*0.01+0.002).to(torch.bfloat16)
print("B weights ok", flush=True)
for M in (1,16):
    x=(torch.randn(M,K,device=dev)*0.5).to(torch.bfloat16)
    ids=torch.stack([torch.randperm(E,device=dev)[:topk] for _ in range(M)]).to(torch.int32)
    tw=torch.rand(M,topk,device=dev); tw=tw/tw.sum(-1,keepdim=True)
    out,_=moe_forward(x,w13,w13s,w2,w2s,ids,tw)
    print(f"  M={M} kernel ok mean={float(out.abs().mean()):.4f}", flush=True)
    o2,_=moe_forward(x,w13,w13s,w2,w2s,ids,tw)
    print("  bitwise", bool(torch.equal(out,o2)), flush=True)
    ref=ref_forward(x,w13,w13s,w2,w2s,ids,tw)
    a=out.float().flatten(); b=ref.float().flatten()
    cos=float(torch.dot(a,b)/(a.norm()*b.norm())); rel=float((a-b).norm()/b.norm())
    print(f"  cosine={cos:.6f} rel={rel:.5f} max={float((a-b).abs().max()):.4f}", flush=True)
    for _ in range(5): moe_forward(x,w13,w13s,w2,w2s,ids,tw)
    torch.cuda.synchronize(); t0=time.perf_counter(); R=50
    for _ in range(R): moe_forward(x,w13,w13s,w2,w2s,ids,tw)
    torch.cuda.synchronize(); dt=(time.perf_counter()-t0)/R
    print(f"  {dt*1e6:.1f} us/call -> 56L {dt*56*1000:.2f} ms ; BW {1.41/(dt*56):.0f} GB/s", flush=True)
