p='/opt/sglang_a100/qwen4_sm80_ops_v8full.cu'
s=open(p).read()
a=s.index('int hc_mix_bf16_v7_forward(')
b=s.index('int hc_combine_rmsnorm_branch_forward(', a)
seg=s[a:b]
for m in ('4','3','2','1'):
    old=f'k_hc_down_bf16_m<{m}><<<gd, 256, 0, st>>>(xr, (const __nv_bfloat16*)wd, t2r, LR, K, inv_hc);'
    new=f'k_hc_down_bf16_with_gate_m<{m}><<<gd, 256, 0, st>>>(xr, (const __nv_bfloat16*)wd, nullptr, t2r, nullptr, LR, HC, K, inv_hc);'
    assert old in seg; seg=seg.replace(old,new)
    old=f'k_hc_up_bf16_lr256_m<{m}><<<gu, 256, 0, st>>>(t2r, (const __nv_bfloat16*)wu, xr, orow, HC, HS, inv_hc);'
    new=f'k_hc_up_bf16_lr256_m_v8<{m}><<<gu, 256, 0, st>>>(t2r, (const __nv_bfloat16*)wu, xr, orow, HC, HS, inv_hc);'
    assert old in seg; seg=seg.replace(old,new)
ext=s.rfind('extern "C" {', 0, a)
proto='''template <int M_FIXED> __global__ __launch_bounds__(256, 4) void k_hc_down_bf16_with_gate_m(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, float*, float*, int, int, int, float);
template <int M_FIXED> __global__ __launch_bounds__(256, 4) void k_hc_up_bf16_lr256_m_v8(const float*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, float);
'''
s=s[:ext]+proto+s[ext:a]+seg+s[b:]
open('/opt/sglang_a100/qwen4_sm80_ops_v8hc.cu','w').write(s)
print('PATCH3_OK')
