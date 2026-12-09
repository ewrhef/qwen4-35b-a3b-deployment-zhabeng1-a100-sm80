import ctypes, torch, time
so=ctypes.CDLL("/opt/qwen4_sm80_ops_v4_test.so")
so.bf16_gemv_m1_forward.restype=ctypes.c_int
so.bf16_gemv_m1_forward.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
N,K=640,2048
torch.manual_seed(0)
x=torch.randn(1,K,device="cuda",dtype=torch.bfloat16).contiguous()
w=torch.randn(N,K,device="cuda",dtype=torch.bfloat16).contiguous()
ref=(x@w.T).contiguous()
out=torch.empty(N,device="cuda",dtype=torch.bfloat16)
rc=so.bf16_gemv_m1_forward(x.data_ptr(), w.data_ptr(), out.data_ptr(), N, K, torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
cos=torch.nn.functional.cosine_similarity(out.float(), ref[0].float(), dim=0).item()
print("rc",rc,"cos",cos,"maxdiff",(out.float()-ref[0].float()).abs().max().item())
for _ in range(5): so.bf16_gemv_m1_forward(x.data_ptr(), w.data_ptr(), out.data_ptr(), N, K, torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
ev1,ev2=torch.cuda.Event(True),torch.cuda.Event(True)
ev1.record()
for _ in range(200): so.bf16_gemv_m1_forward(x.data_ptr(), w.data_ptr(), out.data_ptr(), N, K, torch.cuda.current_stream().cuda_stream)
ev2.record(); torch.cuda.synchronize()
t=ev1.elapsed_time(ev2)/200
print("us/call %.2f  GB/s %.0f" % (t*1000, (N*K*2 + K*2)/ (t*1e-3) /1e9))
