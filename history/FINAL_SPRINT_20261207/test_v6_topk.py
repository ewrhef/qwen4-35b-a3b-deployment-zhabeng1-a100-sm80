import ctypes, os, torch, time
torch.manual_seed(1234)
DEV='cuda'
def load(path):
    lib=ctypes.CDLL(path)
    for n in ('qsa_det_topk_bf16','qsa_det_topk_f32'):
        f=getattr(lib,n); f.restype=ctypes.c_int
        f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,
                    ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    return lib
v4=load('/opt/qwen4_sm80_ops_v4.so'); v6=load('/opt/qwen4_sm80_ops_v6.so')

def run(lib, logits, starts, lengths, topk, dtype):
    rows,width=logits.shape
    out=torch.empty((rows,topk),dtype=torch.int32,device=DEV)
    st=starts.to(torch.int32).contiguous(); ln=lengths.to(torch.int32).contiguous()
    fn=lib.qsa_det_topk_bf16 if dtype=='bf16' else lib.qsa_det_topk_f32
    rc=fn(ctypes.c_void_p(logits.data_ptr()),ctypes.c_void_p(st.data_ptr()),
          ctypes.c_void_p(ln.data_ptr()),ctypes.c_void_p(out.data_ptr()),
          rows,width,topk,1,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize()
    return rc,out

def case(name, rows, width, lengths, topk, dtype, gen):
    if dtype=='bf16': logits=gen(rows,width).to(torch.bfloat16).contiguous()
    else: logits=gen(rows,width).float().contiguous()
    starts=torch.zeros(rows,dtype=torch.int32,device=DEV)
    # random starts, rows in width; use padded width
    starts=torch.randint(0, max(1,width-max(lengths)), (rows,), device=DEV, dtype=torch.int32)
    lens=torch.tensor(lengths,dtype=torch.int32,device=DEV)
    r4,o4=run(v4,logits,starts,lens,topk,dtype)
    r6,o6=run(v6,logits,starts,lens,topk,dtype)
    eq=bool(torch.equal(o4,o6)); nd=int((o4!=o6).sum())
    print(f'{name:24s} {dtype} rows={rows} width={width} topk={topk} len={lengths[:4]} rc={r4}/{r6} eq={eq} diff={nd}', flush=True)
    if not eq:
        idx=torch.nonzero(o4!=o6)[:5]
        print(' first diffs',[(int(i),int(j),int(o4[i,j]),int(o6[i,j]),float(logits[i,starts[i]+o4[i,j]]) if o4[i,j]>=0 else None,float(logits[i,starts[i]+o6[i,j]]) if o6[i,j]>=0 else None) for i,j in idx],flush=True)

# random normal
case('normal-250k',2,250000,[250000,249000],2048,'bf16',lambda r,w: torch.randn(r,w,device=DEV))
case('normal-8k',4,8192,[8192,8000,7000,5000],2048,'bf16',lambda r,w: torch.randn(r,w,device=DEV))
case('normal-512',4,512,[512,500,400,300],128,'bf16',lambda r,w: torch.randn(r,w,device=DEV))
case('fp32-250k',2,250000,[250000,249000],2048,'fp32',lambda r,w: torch.randn(r,w,device=DEV))
# ties: same repeated values
case('ties-250k',1,250000,[250000],2048,'bf16',lambda r,w: torch.zeros(r,w,device=DEV))
case('two-value-250k',1,250000,[250000],2048,'bf16',lambda r,w: torch.remainder(torch.arange(w,device=DEV),2).float().unsqueeze(0).expand(r,-1))
case('few-unique',2,250000,[250000,249000],2048,'bf16',lambda r,w: torch.randint(0,8,(r,w),device=DEV).float())
# topk boundary exactly same bucket: 2048 values high, rest low
def exact_bucket(r,w):
    x=torch.zeros(r,w,device=DEV)
    x[:, :2048]=1.0
    return x
case('exact-bucket',1,250000,[250000],2048,'bf16',exact_bucket)

def hi_bucket_vary(r,w):
    # 2048 values with high byte 0x3f (1.0..1.99), rest 0.5; low bytes vary
    x=torch.full((r,w),0.5,device=DEV)
    import struct
    vals=[]
    for i in range(2048):
        u=0x3f00 | (i & 0xff)
        vals.append(struct.unpack('<f',struct.pack('<I',u<<16))[0])
    x[:, :2048]=torch.tensor(vals,device=DEV)
    return x
case('hi-bucket-vary',1,250000,[250000],2048,'bf16',hi_bucket_vary)
