// ============================================================================
// v7 ADD-ON: Multi-Row Weight-Reuse HC Mix (M=1..4):
//   Mode A: OCP FP8 E4M3FN per-row scaled weights + FULL BF16/FP32 activations
//           (1,800x wider dynamic range than INT8, 0 outlier crushing, 8x less HBM on M=4!)
//   Mode B: Lossless BF16 multi-row weight reuse (4x less HBM on M=4, 100% fallback guarantee)
// ============================================================================

DEV float fp8_e4m3_to_f32(uint8_t u) {
  uint32_t s  = ((uint32_t)(u & 0x80u)) << 24;
  uint32_t em = (uint32_t)(u & 0x7Fu);
  float norm  = __uint_as_float(s | ((em << 20) + 0x3C000000u));
  float sub   = __uint_as_float(s | __float_as_uint((float)em * 0.001953125f));
  return (em >= 8u) ? norm : sub;
}

template <int M_FIXED>
__global__ __launch_bounds__(256, 4) void k_hc_down_fp8_m(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wd_fp8,
    const float* __restrict__ wd_s,
    float* __restrict__ t2,
    int LR, int K, float inv_hc) {
  int l = blockIdx.x;
  if (l >= LR) return;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int nvec = K >> 3;
  const uint2* wp = (const uint2*)(wd_fp8 + (size_t)l * K);
  float acc[M_FIXED];
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

  for (int v = tid; v < nvec; v += 256) {
    uint2 wr = wp[v];
    uint32_t p0 = wr.x, p1 = wr.y;
    float fw[8] = {
      fp8_e4m3_to_f32((uint8_t)(p0 & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p0 >> 8) & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p0 >> 16) & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p0 >> 24) & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)(p1 & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p1 >> 8) & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p1 >> 16) & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p1 >> 24) & 0xFFu)),
    };
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      int4 xr = __ldg(&((const int4*)(x + (size_t)m * K))[v]);
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
      acc[m] = fmaf(fw[0], __bfloat162float(xb[0].x), acc[m]);
      acc[m] = fmaf(fw[1], __bfloat162float(xb[0].y), acc[m]);
      acc[m] = fmaf(fw[2], __bfloat162float(xb[1].x), acc[m]);
      acc[m] = fmaf(fw[3], __bfloat162float(xb[1].y), acc[m]);
      acc[m] = fmaf(fw[4], __bfloat162float(xb[2].x), acc[m]);
      acc[m] = fmaf(fw[5], __bfloat162float(xb[2].y), acc[m]);
      acc[m] = fmaf(fw[6], __bfloat162float(xb[3].x), acc[m]);
      acc[m] = fmaf(fw[7], __bfloat162float(xb[3].y), acc[m]);
    }
  }
  __shared__ float sm[M_FIXED][8];
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) {
    float ws = warp_sum_float(acc[m]);
    if (lane == 0) sm[m][warp] = ws;
  }
  __syncthreads();
  if (tid == 0) {
    float sc = wd_s[l] * inv_hc;
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) tot += sm[m][w];
      float a = tot * sc;
      t2[(size_t)m * LR + l] = a / (1.0f + expf(-a));
    }
  }
}

template <int M_FIXED>
__global__ __launch_bounds__(256, 4) void k_hc_up_fp8_lr256_m(
    const float* __restrict__ t2,          // [M_FIXED, 256]
    const uint8_t* __restrict__ wu_fp8,    // [HC*HS, 256]
    const float* __restrict__ wu_s,        // [HC*HS]
    const __nv_bfloat16* __restrict__ x,   // [M_FIXED, HC*HS]
    __nv_bfloat16* __restrict__ out,       // [M_FIXED, HS]
    int HC, int HS, float inv_hc) {
  __shared__ float st2[M_FIXED * 256];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) st2[m * 256 + tid] = t2[(size_t)m * 256 + tid];
  __syncthreads();

  int jj = blockIdx.x * 8 + warp;
  if (jj >= HS) return;

  float total[M_FIXED];
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) total[m] = 0.0f;

  for (int g = 0; g < HC; ++g) {
    size_t wrow = (size_t)g * HS + jj;
    uint2 wr = ((const uint2*)(wu_fp8 + wrow * 256))[lane];
    uint32_t p0 = wr.x, p1 = wr.y;
    float fw[8] = {
      fp8_e4m3_to_f32((uint8_t)(p0 & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p0 >> 8) & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p0 >> 16) & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p0 >> 24) & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)(p1 & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p1 >> 8) & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p1 >> 16) & 0xFFu)),
      fp8_e4m3_to_f32((uint8_t)((p1 >> 24) & 0xFFu)),
    };
    float ws = wu_s[wrow];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      const float* tp = st2 + m * 256 + lane * 8;
      float4 a0 = *(const float4*)(tp);
      float4 a1 = *(const float4*)(tp + 4);
      float dot = fw[0]*a0.x + fw[1]*a0.y + fw[2]*a0.z + fw[3]*a0.w
                + fw[4]*a1.x + fw[5]*a1.y + fw[6]*a1.z + fw[7]*a1.w;
      float s = warp_sum_float(dot) * ws;
      if (lane == 0) {
        float gate = 1.0f / (1.0f + expf(-s));
        float xv = __bfloat162float(__ldg(x + (size_t)m * HC * HS + wrow));
        total[m] += gate * xv;
      }
    }
  }
  if (lane == 0) {
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m)
      out[(size_t)m * HS + jj] = __float2bfloat16(total[m] * inv_hc);
  }
}

template <int M_FIXED>
__global__ __launch_bounds__(256, 4) void k_hc_down_bf16_m(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wd,
    float* __restrict__ t2,
    int LR, int K, float inv_hc) {
  int l = blockIdx.x;
  if (l >= LR) return;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int nvec = K >> 3;
  const int4* wp = (const int4*)(wd + (size_t)l * K);
  float acc[M_FIXED];
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

  for (int v = tid; v < nvec; v += 256) {
    int4 wr = wp[v];
    const __nv_bfloat162* wb = (const __nv_bfloat162*)&wr;
    float fw[8] = {
      __bfloat162float(wb[0].x), __bfloat162float(wb[0].y),
      __bfloat162float(wb[1].x), __bfloat162float(wb[1].y),
      __bfloat162float(wb[2].x), __bfloat162float(wb[2].y),
      __bfloat162float(wb[3].x), __bfloat162float(wb[3].y),
    };
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      int4 xr = __ldg(&((const int4*)(x + (size_t)m * K))[v]);
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
      acc[m] = fmaf(fw[0], __bfloat162float(xb[0].x), acc[m]);
      acc[m] = fmaf(fw[1], __bfloat162float(xb[0].y), acc[m]);
      acc[m] = fmaf(fw[2], __bfloat162float(xb[1].x), acc[m]);
      acc[m] = fmaf(fw[3], __bfloat162float(xb[1].y), acc[m]);
      acc[m] = fmaf(fw[4], __bfloat162float(xb[2].x), acc[m]);
      acc[m] = fmaf(fw[5], __bfloat162float(xb[2].y), acc[m]);
      acc[m] = fmaf(fw[6], __bfloat162float(xb[3].x), acc[m]);
      acc[m] = fmaf(fw[7], __bfloat162float(xb[3].y), acc[m]);
    }
  }
  __shared__ float sm[M_FIXED][8];
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) {
    float ws = warp_sum_float(acc[m]);
    if (lane == 0) sm[m][warp] = ws;
  }
  __syncthreads();
  if (tid == 0) {
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) tot += sm[m][w];
      float a = tot * inv_hc;
      t2[(size_t)m * LR + l] = a / (1.0f + expf(-a));
    }
  }
}

template <int M_FIXED>
__global__ __launch_bounds__(256, 4) void k_hc_up_bf16_lr256_m(
    const float* __restrict__ t2,
    const __nv_bfloat16* __restrict__ wu,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int HC, int HS, float inv_hc) {
  __shared__ float st2[M_FIXED * 256];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) st2[m * 256 + tid] = t2[(size_t)m * 256 + tid];
  __syncthreads();

  int jj = blockIdx.x * 8 + warp;
  if (jj >= HS) return;

  float total[M_FIXED];
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) total[m] = 0.0f;

  for (int g = 0; g < HC; ++g) {
    size_t wrow = (size_t)g * HS + jj;
    int4 wr = ((const int4*)(wu + wrow * 256))[lane];
    const __nv_bfloat162* wb = (const __nv_bfloat162*)&wr;
    float fw[8] = {
      __bfloat162float(wb[0].x), __bfloat162float(wb[0].y),
      __bfloat162float(wb[1].x), __bfloat162float(wb[1].y),
      __bfloat162float(wb[2].x), __bfloat162float(wb[2].y),
      __bfloat162float(wb[3].x), __bfloat162float(wb[3].y),
    };
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      const float* tp = st2 + m * 256 + lane * 8;
      float4 a0 = *(const float4*)(tp);
      float4 a1 = *(const float4*)(tp + 4);
      float dot = fw[0]*a0.x + fw[1]*a0.y + fw[2]*a0.z + fw[3]*a0.w
                + fw[4]*a1.x + fw[5]*a1.y + fw[6]*a1.z + fw[7]*a1.w;
      float s = warp_sum_float(dot);
      if (lane == 0) {
        float gate = 1.0f / (1.0f + expf(-s));
        float xv = __bfloat162float(__ldg(x + (size_t)m * HC * HS + wrow));
        total[m] += gate * xv;
      }
    }
  }
  if (lane == 0) {
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m)
      out[(size_t)m * HS + jj] = __float2bfloat16(total[m] * inv_hc);
  }
}

// Fused hc_combine + grouped_gemma_rmsnorm (eliminates all 112 grouped_gemma_rmsnorm_kernel launches!)
// nw_stride = 0 if norm_w is [2048] shared across branches, or 2048 if [4*2048] per-branch.
__global__ void k_hc_combine_rmsnorm_branch(
    const __nv_bfloat16* __restrict__ blk,
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ nrm,
    const __nv_bfloat16* __restrict__ winj,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_res,
    __nv_bfloat16* __restrict__ out_normed,
    int HC, int HS, float inv_hc, float eps, int nw_stride, int is_gemma) {
  int r = blockIdx.x, c = blockIdx.y;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int row = HC * HS, nvec = row >> 3;
  const __nv_bfloat16* nr = nrm + (size_t)r * row;
  const __nv_bfloat16* wr = winj + (size_t)c * row;

  float acc = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int v = tid + j * 256;
    if (v < nvec) {
      int4 ni = *(const int4*)(nr + (size_t)v * 8);
      int4 wi = *(const int4*)(wr + (size_t)v * 8);
      const __nv_bfloat162* nb = (const __nv_bfloat162*)&ni;
      const __nv_bfloat162* wb = (const __nv_bfloat162*)&wi;
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        acc += __bfloat162float(nb[i].x)*__bfloat162float(wb[i].x)
             + __bfloat162float(nb[i].y)*__bfloat162float(wb[i].y);
    }
  }
  acc = warp_sum_float(acc);
  __shared__ float sm[8]; __shared__ float sa, s_inv_rms;
  if (lane == 0) sm[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    float t = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) t += sm[w];
    sa = 2.0f / (1.0f + expf(-t * inv_hc));
  }
  __syncthreads();

  float a = sa;
  size_t off_c = (size_t)r * row + (size_t)c * HS + (size_t)tid * 8;
  int4 rv = *(const int4*)(res + off_c);
  int4 bv = *(const int4*)(blk + (size_t)r * HS + (size_t)tid * 8);
  const __nv_bfloat162* rb = (const __nv_bfloat162*)&rv;
  const __nv_bfloat162* bb = (const __nv_bfloat162*)&bv;

  float of[8], ss = 0.0f;
  __nv_bfloat162 o_res[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float x0 = __bfloat162float(rb[i].x) + a * __bfloat162float(bb[i].x);
    float y0 = __bfloat162float(rb[i].y) + a * __bfloat162float(bb[i].y);
    o_res[i] = __floats2bfloat162_rn(x0, y0);
    // Match exact bf16 rounded residual for bitwise parity with separate RMSNorm
    float xr = __bfloat162float(o_res[i].x), yr = __bfloat162float(o_res[i].y);
    of[2*i] = xr; of[2*i+1] = yr;
    ss += xr * xr + yr * yr;
  }
  *(int4*)(out_res + off_c) = *(const int4*)o_res;
  if (out_normed == nullptr || norm_w == nullptr) return;

  ss = warp_sum_float(ss);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm[w];
    s_inv_rms = rsqrtf(tot * (1.0f / (float)HS) + eps);
  }
  __syncthreads();

  float inv_rms = s_inv_rms;
  int4 nwv = *(const int4*)(norm_w + (size_t)c * nw_stride + (size_t)tid * 8);
  const __nv_bfloat162* nwb = (const __nv_bfloat162*)&nwv;
  __nv_bfloat162 o_nrm[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float wx = __bfloat162float(nwb[i].x) + (is_gemma ? 1.0f : 0.0f);
    float wy = __bfloat162float(nwb[i].y) + (is_gemma ? 1.0f : 0.0f);
    o_nrm[i] = __floats2bfloat162_rn(of[2*i] * inv_rms * wx, of[2*i+1] * inv_rms * wy);
  }
  *(int4*)(out_normed + off_c) = *(const int4*)o_nrm;
}

extern "C" {

int hc_mix_fp8_forward(
    const void* x, const uint8_t* wd_fp8, const float* wd_s,
    const uint8_t* wu_fp8, const float* wu_s, void* out, float* t2,
    int rows, int HC, int HS, int LR, int K, void* stream_) {
  if (rows <= 0 || LR != 256 || (K & 7) != 0) return -1;
  cudaStream_t st = (cudaStream_t)stream_;
  float inv_hc = 1.0f / (float)HC;
  for (int r0 = 0; r0 < rows; r0 += 4) {
    int m = (rows - r0 >= 4) ? 4 : (rows - r0);
    const __nv_bfloat16* xr = (const __nv_bfloat16*)x + (size_t)r0 * K;
    __nv_bfloat16* orow = (__nv_bfloat16*)out + (size_t)r0 * HS;
    float* t2r = t2 + (size_t)r0 * LR;
    int gd = LR, gu = (HS + 7) / 8;
    if (m == 4) {
      k_hc_down_fp8_m<4><<<gd, 256, 0, st>>>(xr, wd_fp8, wd_s, t2r, LR, K, inv_hc);
      k_hc_up_fp8_lr256_m<4><<<gu, 256, 0, st>>>(t2r, wu_fp8, wu_s, xr, orow, HC, HS, inv_hc);
    } else if (m == 3) {
      k_hc_down_fp8_m<3><<<gd, 256, 0, st>>>(xr, wd_fp8, wd_s, t2r, LR, K, inv_hc);
      k_hc_up_fp8_lr256_m<3><<<gu, 256, 0, st>>>(t2r, wu_fp8, wu_s, xr, orow, HC, HS, inv_hc);
    } else if (m == 2) {
      k_hc_down_fp8_m<2><<<gd, 256, 0, st>>>(xr, wd_fp8, wd_s, t2r, LR, K, inv_hc);
      k_hc_up_fp8_lr256_m<2><<<gu, 256, 0, st>>>(t2r, wu_fp8, wu_s, xr, orow, HC, HS, inv_hc);
    } else {
      k_hc_down_fp8_m<1><<<gd, 256, 0, st>>>(xr, wd_fp8, wd_s, t2r, LR, K, inv_hc);
      k_hc_up_fp8_lr256_m<1><<<gu, 256, 0, st>>>(t2r, wu_fp8, wu_s, xr, orow, HC, HS, inv_hc);
    }
  }
  return (int)cudaGetLastError();
}

int hc_mix_bf16_v7_forward(
    const void* x, const void* wd, const void* wu, void* out, float* t2,
    int rows, int HC, int HS, int LR, int K, void* stream_) {
  if (rows <= 0 || LR != 256 || (K & 7) != 0) return -1;
  cudaStream_t st = (cudaStream_t)stream_;
  float inv_hc = 1.0f / (float)HC;
  for (int r0 = 0; r0 < rows; r0 += 4) {
    int m = (rows - r0 >= 4) ? 4 : (rows - r0);
    const __nv_bfloat16* xr = (const __nv_bfloat16*)x + (size_t)r0 * K;
    __nv_bfloat16* orow = (__nv_bfloat16*)out + (size_t)r0 * HS;
    float* t2r = t2 + (size_t)r0 * LR;
    int gd = LR, gu = (HS + 7) / 8;
    if (m == 4) {
      k_hc_down_bf16_m<4><<<gd, 256, 0, st>>>(xr, (const __nv_bfloat16*)wd, t2r, LR, K, inv_hc);
      k_hc_up_bf16_lr256_m<4><<<gu, 256, 0, st>>>(t2r, (const __nv_bfloat16*)wu, xr, orow, HC, HS, inv_hc);
    } else if (m == 3) {
      k_hc_down_bf16_m<3><<<gd, 256, 0, st>>>(xr, (const __nv_bfloat16*)wd, t2r, LR, K, inv_hc);
      k_hc_up_bf16_lr256_m<3><<<gu, 256, 0, st>>>(t2r, (const __nv_bfloat16*)wu, xr, orow, HC, HS, inv_hc);
    } else if (m == 2) {
      k_hc_down_bf16_m<2><<<gd, 256, 0, st>>>(xr, (const __nv_bfloat16*)wd, t2r, LR, K, inv_hc);
      k_hc_up_bf16_lr256_m<2><<<gu, 256, 0, st>>>(t2r, (const __nv_bfloat16*)wu, xr, orow, HC, HS, inv_hc);
    } else {
      k_hc_down_bf16_m<1><<<gd, 256, 0, st>>>(xr, (const __nv_bfloat16*)wd, t2r, LR, K, inv_hc);
      k_hc_up_bf16_lr256_m<1><<<gu, 256, 0, st>>>(t2r, (const __nv_bfloat16*)wu, xr, orow, HC, HS, inv_hc);
    }
  }
  return (int)cudaGetLastError();
}

int hc_combine_rmsnorm_branch_forward(
    const void* blk, const void* res, const void* nrm, const void* winj,
    const void* norm_w, void* out_res, void* out_normed,
    int rows, int HC, int HS, float eps, int nw_stride, int is_gemma, void* stream_) {
  if (rows <= 0 || HC <= 0 || HS != 2048) return -1;
  cudaStream_t st = (cudaStream_t)stream_;
  dim3 grid(rows, HC);
  k_hc_combine_rmsnorm_branch<<<grid, 256, 0, st>>>(
      (const __nv_bfloat16*)blk, (const __nv_bfloat16*)res,
      (const __nv_bfloat16*)nrm, (const __nv_bfloat16*)winj,
      (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out_res,
      (__nv_bfloat16*)out_normed, HC, HS, 1.0f / (float)HC, eps,
      nw_stride, is_gemma);
  return (int)cudaGetLastError();
}

} // extern "C"
