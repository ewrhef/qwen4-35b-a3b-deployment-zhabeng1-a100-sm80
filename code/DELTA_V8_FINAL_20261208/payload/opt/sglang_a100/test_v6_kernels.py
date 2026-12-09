import ctypes, os, sys, time, torch
torch.manual_seed(0)
DEV='cuda'
V6=ctypes.CDLL('/opt/qwen4_sm80_ops_v6.so')
V4=ctypes.CDLL('/opt/qwen4_sm80_ops_v4.so')
for L in (V6,V4):
    L.qsa_det_topk_bf16.restype=ctypes.c_int
    L.qsa_det_topk_bf16.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
V6.moe_dp4a_smallm_forward.restype=ctypes.c_int
V6.moe_dp4a_smallm_forward.argtypes=[ctypes.c_void_p]*13+[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
V6.dense_dp4a_g64_fused_forward.restype=ctypes.c_int
V6.dense_dp4a_g64_fused_forward.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
V6.dense_dp4a_g64_fused_forward_f32.restype=ctypes.c_int
V6.dense_dp4a_g64_fused_forward_f32.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
V6.hc_mix_int8_forward.restype=ctypes.c_int
V6.hc_mix_int8_forward.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
V6.qsa_extract_fp4_to_bf16.restype=ctypes.c_int
V6.qsa_extract_fp4_to_bf16.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]+[ctypes.c_void_p]*7+[ctypes.c_int]*5+[ctypes.c_float,ctypes.c_float,ctypes.c_void_p]
V6.bf16_linear_smallm_forward.restype=ctypes.c_int
V6.bf16_linear_smallm_forward.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
S=torch.cuda.current_stream().cuda_stream

def cp(t): return ctypes.c_void_p(t.data_ptr())

def topk_case(name, bits):
    # bits: int16 CUDA tensor of BF16 bit patterns, one row
    logits = bits.view(torch.bfloat16).contiguous()
    n=logits.numel(); topk=2048; desc=1
    out4=torch.empty((1,topk),dtype=torch.int32,device=DEV)
    out6=torch.empty_like(out4)
    lens=torch.tensor([n],dtype=torch.int32,device=DEV)
    st=torch.tensor([0],dtype=torch.int32,device=DEV)
    V4.qsa_det_topk_bf16(cp(logits),cp(st),cp(lens),cp(out4),1,n,topk,desc,ctypes.c_void_p(S))
    V6.qsa_det_topk_bf16(cp(logits),cp(st),cp(lens),cp(out6),1,n,topk,desc,ctypes.c_void_p(S))
    torch.cuda.synchronize()
    eq=bool(torch.equal(out4,out6)); diff=int((out4!=out6).sum())
    vals4=logits[out4[0]].float(); vals6=logits[out6[0]].float()
    # deterministic sort of values by oracle
    refv=torch.sort(logits.float(),descending=True).values[:topk]
    vok=bool(torch.equal(vals6,vals4))
    print(f'TOPK {name}: eq={eq} diff={diff} vals_match={vok} top1={vals6[0].item():.6g}',flush=True)
    return eq and diff==0 and vok

def make_w(N,K,E=1):
    w=torch.randn(E,N,K,device=DEV,dtype=torch.bfloat16)
    s=(w.abs().amax(dim=-1,keepdim=True)/127).clamp(min=1e-8)
    wq=torch.round(w.float()/s).clamp(-127,127).to(torch.int8).contiguous()
    return wq,s.reshape(E,N).float().contiguous()

def quant_act(x):
    M,K=x.shape
    xg=x.float().view(M,K//64,64)
    amax=xg.abs().amax(-1,keepdim=True)
    s=(amax/127).clamp(min=1e-8)
    q=torch.round(xg/s).clamp(-127,127)
    return q.view(M,K).to(torch.int8).contiguous(), s.squeeze(-1).contiguous()

def test_moe(M):
    E,I,K=4,512,2048
    w13,s13=make_w(2*I,K,E); w2,s2=make_w(K,I,E)
    x=torch.randn(M,K,device=DEV,dtype=torch.bfloat16).contiguous()
    ids=torch.randint(0,E,(M*8,),device=DEV,dtype=torch.int32).contiguous()
    tw=torch.randn(M*8,device=DEV,dtype=torch.bfloat16).abs().contiguous()
    h=torch.empty(M*8,I,device=DEV,dtype=torch.bfloat16)
    out=torch.empty(M,K,device=DEV,dtype=torch.bfloat16)
    xq=torch.empty(M,K,device=DEV,dtype=torch.int8); xs=torch.empty(M,K//64,device=DEV,dtype=torch.float32)
    hq=torch.empty(M*8,I,device=DEV,dtype=torch.int8); hs=torch.empty(M*8,I//64,device=DEV,dtype=torch.float32)
    def call():
        return V6.moe_dp4a_smallm_forward(cp(x),cp(w13),cp(s13),cp(w2),cp(s2),cp(ids),cp(tw),cp(xq),cp(xs),cp(h),cp(hq),cp(hs),cp(out),M,0,1,ctypes.c_void_p(S))
    rc=call(); torch.cuda.synchronize()
    # exact reference to the kernel's quantized arithmetic (fp32 merge)
    aq,asc=quant_act(x); af=(aq.float().view(M,K//64,64)*asc.view(M,K//64,1)).reshape(M,K)
    w13f=w13.float()*s13.view(E,2*I,1)
    w2f=w2.float()*s2.view(E,K,1)
    ref=torch.zeros(M,K,device=DEV,dtype=torch.float32)
    for m in range(M):
        for e in range(8):
            eid=int(ids[m*8+e]); g=af[m]@w13f[eid,:I].T; u=af[m]@w13f[eid,I:].T
            hv=(torch.nn.functional.silu(g)*u)
            # kernel quantizes h to int8 group64 before down; emulate
            hq2,hsc=quant_act(hv.view(1,-1))
            hf=(hq2.float().view(1,I//64,64)*hsc.view(1,I//64,1)).reshape(1,I)
            ref[m]+=tw[m*8+e].float()*(hf[0]@w2f[eid].T)
    cos=torch.nn.functional.cosine_similarity(out.float().flatten(),ref.flatten(),0).item()
    md=(out.float()-ref).abs().max().item()
    out2=torch.empty_like(out); buf=h.clone()
    rc2=V6.moe_dp4a_smallm_forward(cp(x),cp(w13),cp(s13),cp(w2),cp(s2),cp(ids),cp(tw),cp(xq),cp(xs),cp(buf),cp(hq),cp(hs),cp(out2),M,0,1,ctypes.c_void_p(S))
    torch.cuda.synchronize(); bit=bool(torch.equal(out.view(torch.int16),out2.view(torch.int16)))
    print(f'MOE M={M} rc={rc}/{rc2} cos={cos:.6f} maxdiff={md:.5f} bit={bit}',flush=True)
    return cos>=0.9999 and bit

def test_dense(M):
    N,K=4096,2048
    w,ws=make_w(N,K); w=w[0].contiguous(); ws=ws[0].contiguous()
    x=torch.randn(M,K,device=DEV,dtype=torch.bfloat16).contiguous()
    xq=torch.empty(M,K,device=DEV,dtype=torch.int8); xs=torch.empty(M,K//64,device=DEV,dtype=torch.float32)
    out=torch.empty(M,N,device=DEV,dtype=torch.bfloat16)
    rc=V6.dense_dp4a_g64_fused_forward(cp(x),cp(w),cp(ws),ctypes.c_void_p(0),cp(xq),cp(xs),cp(out),M,N,K,ctypes.c_void_p(S))
    torch.cuda.synchronize()
    aq,asc=quant_act(x); af=(aq.float().view(M,K//64,64)*asc.view(M,K//64,1)).reshape(M,K)
    ref=af@(w.float()*ws.view(N,1)).T
    cos=torch.nn.functional.cosine_similarity(out.float().flatten(),ref.flatten(),0).item()
    md=(out.float()-ref).abs().max().item()
    print(f'DENSE M={M} rc={rc} cos={cos:.6f} maxdiff={md:.5f}',flush=True)
    # fp32 lm-head path
    outf=torch.empty(M,N,device=DEV,dtype=torch.float32)
    rc2=V6.dense_dp4a_g64_fused_forward_f32(cp(x),cp(w),cp(ws),ctypes.c_void_p(0),cp(xq),cp(xs),cp(outf),M,N,K,ctypes.c_void_p(S))
    torch.cuda.synchronize()
    cosf=torch.nn.functional.cosine_similarity(outf.float().flatten(),ref.flatten(),0).item()
    print(f'DENSE_F32 M={M} rc={rc2} cos={cosf:.6f}',flush=True)
    return cos>=0.99995 and cosf>=0.99995

def test_hc(M):
    HC,HS,K=4,2048,8192
    x=torch.randn(M,HC*HS,device=DEV,dtype=torch.bfloat16).contiguous()
    wd=torch.randn(256,K,device=DEV,dtype=torch.bfloat16)
    wu=torch.randn(HC*HS,256,device=DEV,dtype=torch.bfloat16)
    def q(w):
        s=(w.abs().amax(dim=1,keepdim=True)/127).clamp(min=1e-8)
        q=torch.round(w.float()/s).clamp(-127,127).to(torch.int8).contiguous()
        return q,s.reshape(-1).float().contiguous()
    def qg(w,g=64):
        rows,K=w.shape; wg=w.float().view(rows,K//g,g)
        s=(wg.abs().amax(dim=2,keepdim=True)/127).clamp(min=1e-8)
        q=torch.round(wg/s).clamp(-127,127).to(torch.int8).reshape(rows,K).contiguous()
        return q,s.reshape(rows,K//g).float().contiguous()
    wdq,wds=qg(wd); wuq,wus=q(wu)
    out=torch.empty(M,HS,device=DEV,dtype=torch.bfloat16)
    t2=torch.empty(8,256,device=DEV,dtype=torch.float32)
    rc=V6.hc_mix_int8_forward(cp(x),cp(wdq),cp(wds),cp(wuq),cp(wus),cp(out),cp(t2),M,HC,HS,256,K,ctypes.c_void_p(S))
    torch.cuda.synchronize()
    # reference exact quantized math for down and up
    xq,xs=quant_act(x)
    xd=(xq.float().view(M,K//64,64)*xs.view(M,K//64,1)).reshape(M,K)
    down=(xd@((wdq.float().view(256,K//64,64)*wds[...,None]).reshape(256,K)).T)/HC
    t=torch.nn.functional.silu(down)
    # v6 up keeps t2 in FP32; only up weights are int8
    up=t@(wuq.float()*wus.view(HC*HS,1)).T
    gate=torch.sigmoid(up).view(M,HC,HS)
    ref=(gate*xd.view(M,HC,HS)).mean(1)
    cos=torch.nn.functional.cosine_similarity(out.float().flatten(),ref.flatten(),0).item()
    md=(out.float()-ref).abs().max().item()
    print(f'HC M={M} rc={rc} cos={cos:.6f} maxdiff={md:.5f}',flush=True)
    return cos>=0.9999

def test_fp4():
    from sglang.srt.layers.quantization.kvfp4_tensor import FP4MXBlock16KVQuantizeUtil
    slots,H,D=2050,2,256; tokens=2048; topk=tokens
    x=torch.randn(slots,H,D,device=DEV,dtype=torch.bfloat16)
    packed,sf=FP4MXBlock16KVQuantizeUtil.batched_quantize(x)
    pb=packed.contiguous(); sb=sf.view(torch.uint8).contiguous()
    deq=FP4MXBlock16KVQuantizeUtil.batched_dequantize(pb,sb,dtype=torch.bfloat16)
    req_to_token=torch.arange(slots,dtype=torch.int32,device=DEV).view(1,-1)
    req_indices=torch.zeros(1,dtype=torch.int32,device=DEV)
    seq_lens=torch.tensor([tokens],dtype=torch.int32,device=DEV)
    topk_idx=torch.arange(topk,dtype=torch.int32,device=DEV).view(1,-1)
    cu=torch.tensor([0,tokens],dtype=torch.int32,device=DEV)
    compact=torch.empty(tokens,dtype=torch.int32,device=DEV)
    outk=torch.empty(tokens,H,D,device=DEV,dtype=torch.bfloat16); outv=torch.empty_like(outk)
    # choose slots 0..tokens-1; keep physical slots direct
    rc=V6.qsa_extract_fp4_to_bf16(cp(pb),cp(sb),cp(pb),cp(sb),cp(req_to_token),slots,cp(req_indices),cp(topk_idx),cp(seq_lens),cp(cu),cp(compact),cp(outk),cp(outv),1,topk,H,D,0,1.0,1.0,ctypes.c_void_p(S))
    torch.cuda.synchronize()
    ref=deq[:tokens].float(); got=outk.float()
    md=(got-ref).abs().max().item(); exact=bool(torch.equal(got,ref))
    cos=torch.nn.functional.cosine_similarity(got.flatten(),ref.flatten(),0).item()
    print(f'FP4 rc={rc} exact={exact} maxdiff={md:.8f} cos={cos:.7f}',flush=True)
    return md==0.0 or exact

def main():
    print('START',flush=True)
    # topk tie: same high byte, varied low byte; and normal
    n=250000
    low=torch.randint(0,256,(n,),dtype=torch.int16,device=DEV)
    bits=((torch.tensor(0x3F00,dtype=torch.int32,device=DEV))|low.to(torch.int32)).to(torch.int16)
    topk_case('hi-byte-tie-250k',bits)
    normal=torch.randn(n,device=DEV,dtype=torch.float32).to(torch.bfloat16).view(torch.int16).contiguous()
    topk_case('normal-250k',normal)
    ok=True
    ok&=test_dense(1); ok&=test_dense(4)
    ok&=test_moe(1); ok&=test_moe(4); ok&=test_moe(8)
    ok&=test_hc(1); ok&=test_hc(4)
    ok&=test_fp4()
    # bf16 smallm against torch linear
    M,N,K=4,2048,4096
    a=torch.randn(M,K,device=DEV,dtype=torch.bfloat16).contiguous()
    w=torch.randn(N,K,device=DEV,dtype=torch.bfloat16).contiguous()
    out=torch.empty(M,N,device=DEV,dtype=torch.bfloat16)
    rc=V6.bf16_linear_smallm_forward(cp(a),cp(w),ctypes.c_void_p(0),cp(out),M,N,K,ctypes.c_void_p(S))
    torch.cuda.synchronize(); ref=a.float()@w.float().T
    cos=torch.nn.functional.cosine_similarity(out.float().flatten(),ref.flatten(),0).item()
    print(f'BF16_SMALLM M={M} rc={rc} cos={cos:.6f}',flush=True); ok &= cos>=0.9999
    print('ALL_OK' if ok else 'SOME_FAIL',flush=True)

main()
