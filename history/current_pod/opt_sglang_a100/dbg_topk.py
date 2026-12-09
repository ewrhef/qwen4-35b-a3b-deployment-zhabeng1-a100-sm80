import ctypes, torch
lib = ctypes.CDLL("/opt/qwen4_sm80_ops_v3.so")
lib.qsa_det_topk_f32.restype = ctypes.c_int
torch.manual_seed(0)
rows, L, topk = 4, 5000, 2048
lg = torch.randint(0, 16, (rows, L)).float().cuda()
out = torch.zeros((rows, topk), dtype=torch.int32, device="cuda")
lens = torch.full((rows,), L, dtype=torch.int32, device="cuda")
lib.qsa_det_topk_f32(ctypes.c_void_p(lg.data_ptr()), None, ctypes.c_void_p(lens.data_ptr()),
                     ctypes.c_void_p(out.data_ptr()), rows, L, topk, 1, None)
torch.cuda.synchronize()
print("neg1:", int((out < 0).sum()), "min:", int(out.min()), "max:", int(out.max()))
vals = lg.gather(1, out.long().clamp(min=0))
ref = torch.topk(lg, topk, dim=1).values
print("row0 kernel first10 vals", vals[0, :10].tolist())
print("row0 ref first10 vals", ref[0, :10].tolist())
print("kernel sorted desc == ref?", torch.equal(vals.sort(descending=True).values, ref))
print("sum kernel", vals.sum().item(), "sum ref", ref.sum().item())
print("row0 idx first10", out[0,:10].tolist())
print("row0 idx last10", out[0,-10:].tolist())
