import re
p='qwen4_sm80_ops_v4.cu'
s=open(p).read()
a=s.index('__global__ void k_hc_down')
b=s.index('int hc_mix_forward')
new='''__global__ void k_hc_down(const __nv_bfloat16* __restrict__ x,
                          const __nv_bfloat16* __restrict__ wd,
                          float* __restrict__ t2, int K, int LR, float inv_hc,
                          int n_per_blk) {
  int r = blockIdx.x;
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int n = blockIdx.y * 8 + warp;
  if (n >= LR) return;
  const int4* wv = (const int4*)(wd + (size_t)n * K);
  const int4* xv = (const int4*)(x + (size_t)r * K);
  int nv = K >> 3;
  float acc = 0.0f;
  for (int v = lane; v < nv; v += 32) {
    int4 wi = __ldg(&wv[v]);
    int4 xi = __ldg(&xv[v]);
    const __nv_bfloat162* wb = (const __nv_bfloat162*)&wi;
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xi;
    acc += __bfloat162float(wb[0].x) * __bfloat162float(xb[0].x)
         + __bfloat162float(wb[0].y) * __bfloat162float(xb[0].y)
         + __bfloat162float(wb[1].x) * __bfloat162float(xb[1].x)
         + __bfloat162float(wb[1].y) * __bfloat162float(xb[1].y)
         + __bfloat162float(wb[2].x) * __bfloat162float(xb[2].x)
         + __bfloat162float(wb[2].y) * __bfloat162float(xb[2].y)
         + __bfloat162float(wb[3].x) * __bfloat162float(xb[3].x)
         + __bfloat162float(wb[3].y) * __bfloat162float(xb[3].y);
  }
  acc = warp_sum_float(acc);
  if (lane == 0) {
    float a = acc * inv_hc;
    t2[(size_t)r * LR + n] = a * (1.0f / (1.0f + expf(-a)));
  }
}

__global__ void k_hc_up(const float* __restrict__ t2,
                        const __nv_bfloat16* __restrict__ wu,
                        const __nv_bfloat16* __restrict__ x,
                        __nv_bfloat16* __restrict__ out,
                        int LR, int HC, int HS, float inv_hc) {
  int r = blockIdx.x;
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int jj = blockIdx.y * 8 + warp;
  if (jj >= HS) return;
  const float* t = t2 + (size_t)r * LR;
  float total = 0.0f;
  for (int g = 0; g < HC; ++g) {
    const int4* wv = (const int4*)(wu + ((size_t)(g * HS + jj)) * LR);
    float acc = 0.0f;
    for (int v = lane; v < (LR >> 3); v += 32) {
      int4 wi = __ldg(&wv[v]);
      const float* tq = t + v * 8;
      float4 a0 = *(const float4*)(tq);
      float4 a1 = *(const float4*)(tq + 4);
      const __nv_bfloat162* b = (const __nv_bfloat162*)&wi;
      acc += a0.x * __bfloat162float(b[0].x) + a0.y * __bfloat162float(b[0].y)
           + a0.z * __bfloat162float(b[1].x) + a0.w * __bfloat162float(b[1].y)
           + a1.x * __bfloat162float(b[2].x) + a1.y * __bfloat162float(b[2].y)
           + a1.z * __bfloat162float(b[3].x) + a1.w * __bfloat162float(b[3].y);
    }
    acc = warp_sum_float(acc);
    float gate = 1.0f / (1.0f + expf(-acc));
    float xv = __bfloat162float(__ldg(x + (size_t)r * HC * HS + (size_t)g * HS + jj));
    total += gate * xv;
  }
  if (lane == 0) out[(size_t)r * HS + jj] = __float2bfloat16(total * inv_hc);
}

'''
s=s[:a]+new+s[b:]
s=s.replace('''  k_hc_down<<<dim3(rows, nblk), 128, smem, st>>>(
      (const __nv_bfloat16*)x, (const __nv_bfloat16*)wd, t2, K, LR, inv, 4);''','''  k_hc_down<<<dim3(rows, (LR + 7) / 8), 256, 0, st>>>(
      (const __nv_bfloat16*)x, (const __nv_bfloat16*)wd, t2, K, LR, inv, 8);''')
s=s.replace('''  int jblk = (HS + 63) / 64;
  k_hc_up<<<dim3(rows, jblk), 256, 0, st>>>(''','''  int jblk = (HS + 7) / 8;
  k_hc_up<<<dim3(rows, jblk), 256, 0, st>>>(''')
s=s.replace('  int nblk = (LR + 3) / 4;\n  size_t smem = (size_t)K * sizeof(__nv_bfloat16);','  size_t smem = 0;')
open(p,'w').write(s)
print('patched')
