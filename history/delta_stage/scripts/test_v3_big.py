import ctypes, torch, time
lib = ctypes.CDLL("/opt/qwen4_sm80_ops_v4.so")
for n in ("moe_dp4a_smallm_forward","dense_dp4a_smallm_forward"):
    getattr(lib,n).restype = ctypes.c_int
dev="cuda"; T=torch
def q64(x):  # [M,K] bf16 -> int8 [M,K], scales [M,K//64]
    M,K=x.shape; xg=x.float().view(M,K//64,64)
    mx=xg.abs().amax(-1,keepdim=True).clamp(min=1e-8)
    sc=mx/127.0
    q=(xg/sc).round().clamp(-127,127).to(torch.int8).view(M,K)
    return q, sc.squeeze(-1).contiguous()

# ---- MoE (E=256,K=2048,I=512, topk=8) ----
E,K,I,M,TOPK=256,2048,512,4,8
w13=(T.randint(-127,127,(E,2*I,K),device=dev,dtype=T.int8))
w2=(T.randint(-127,127,(E,K,I),device=dev,dtype=T.int8))
s13=(T.rand(E,2*I,device=dev)*0.02+1e-3).float()
s2=(T.rand(E,K,device=dev)*0.02+1e-3).float()
x=(T.randn(M,K,device=dev,dtype=T.bfloat16)*0.5)
ids=T.randint(0,E,(M,TOPK),device=dev,dtype=T.int32)
wts=T.rand(M,TOPK,device=dev,dtype=T.float32); wts/=wts.sum(-1,keepdim=True)
buf={k:T.empty(s,dtype=d,device=dev) for k,s,d in [
 ("xq",(8,K),T.int8),("xs",(8,K//64),T.float32),("h",(64,I),T.bfloat16),
 ("hq",(64,I),T.int8),("hs",(64,I//64),T.float32),("out",(8,K),T.bfloat16)]}
def run_moe():
    rc=lib.moe_dp4a_smallm_forward(ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(w13.data_ptr()),
      ctypes.c_void_p(s13.reshape(-1).contiguous().data_ptr()),ctypes.c_void_p(w2.data_ptr()),
      ctypes.c_void_p(s2.reshape(-1).contiguous().data_ptr()),ctypes.c_void_p(ids.data_ptr()),
      ctypes.c_void_p(wts.data_ptr()),ctypes.c_void_p(buf["xq"].data_ptr()),ctypes.c_void_p(buf["xs"].data_ptr()),
      ctypes.c_void_p(buf["h"].data_ptr()),ctypes.c_void_p(buf["hq"].data_ptr()),ctypes.c_void_p(buf["hs"].data_ptr()),
      ctypes.c_void_p(buf["out"].data_ptr()),M,0,0,ctypes.c_void_p(T.cuda.current_stream().cuda_stream))
    assert rc==0, rc
run_moe(); T.cuda.synchronize()
xq,xs=q64(x)
s13f=s13.reshape(-1).contiguous(); s2f=s2.reshape(-1).contiguous()
ref=T.zeros(M,K,device=dev,dtype=T.float32)
h_ref=T.zeros(M*TOPK,I,device=dev)
for m in range(M):
  for e_i in range(TOPK):
    e=int(ids[m,e_i]); g=(xq[m].float().view(1,K//64,64)*xs[m].view(1,K//64,1)).view(1,K)
    u=(g@w13[e,:I].float().T)*s13[e,:I]
    v=(g@w13[e,I:].float().T)*s13[e,I:]
    hh=T.nn.functional.silu(u)*v
    hq_,hs_=q64(hh.to(T.bfloat16))
    o=(hq_.float().view(1,I//64,64)*hs_.view(1,I//64,1)).view(1,I)@w2[e].float().T*s2[e]
    ref[m]+=o[0]*wts[m,e_i].item()
cos=T.nn.functional.cosine_similarity(ref.flatten(),buf["out"][:M].float().flatten(),dim=0).item()
md=(ref-buf["out"][:M].float()).abs().max().item()
print("MOE cos=%.6f maxdiff=%.4f" % (cos,md))
for _ in range(3): run_moe()
T.cuda.synchronize(); t0=time.perf_counter()
for _ in range(30): run_moe()
T.cuda.synchronize(); print("MOE M=4 %.1f us -> %.0f GB/s" % ((time.perf_counter()-t0)/30*1e6,(w13.numel()+w2.numel())/1e9/((time.perf_counter()-t0)/30)))

# ---- Dense lm_head size: N=248320, K=2048, M=1 ----
N=248320
wd=T.randint(-127,127,(N,K),device=dev,dtype=T.int8)
sd=(T.rand(N,device=dev)*0.01+1e-3).float()
b=T.randn(N,device=dev,dtype=T.bfloat16)*0.01
xd=T.randn(1,K,device=dev,dtype=T.bfloat16)*0.5
dbuf={"xq":T.empty((8,K),dtype=T.int8,device=dev),"xs":T.empty((8,K//64),dtype=T.float32,device=dev),
      "out":T.empty((8,N),dtype=T.bfloat16,device=dev)}
def run_dense(Mm):
    xm=T.randn(Mm,K,device=dev,dtype=T.bfloat16)
    rc=lib.dense_dp4a_smallm_forward(ctypes.c_void_p(xm.data_ptr()),ctypes.c_void_p(wd.data_ptr()),
      ctypes.c_void_p(sd.data_ptr()),ctypes.c_void_p(b.data_ptr()),ctypes.c_void_p(dbuf["xq"].data_ptr()),
      ctypes.c_void_p(dbuf["xs"].data_ptr()),ctypes.c_void_p(dbuf["out"].data_ptr()),Mm,N,K,
      ctypes.c_void_p(T.cuda.current_stream().cuda_stream))
    assert rc==0, rc
    refd=(xm.float()@wd.float().T)*sd
    return T.nn.functional.cosine_similarity(refd.flatten(),dbuf["out"][:Mm].float().flatten(),dim=0).item(), xm
for Mm in (1,4):
    c,_=run_dense(Mm); T.cuda.synchronize(); print("DENSE N=%d M=%d cos=%.6f" % (N,Mm,c))
    for _ in range(3): run_dense(Mm)
    T.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(30): run_dense(Mm)
    T.cuda.synchronize(); dt=(time.perf_counter()-t0)/30
    print("DENSE M=%d %.0f us -> %.0f GB/s (weight 0.508 GB)" % (Mm, dt*1e6, wd.numel()*1/1e9/dt))
