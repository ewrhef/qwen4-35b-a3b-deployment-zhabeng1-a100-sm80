// ============================================================================
// v8 UNIFIED HC SUITE:
//   1. 8-warp Split-K + 128-bit LDG.128 (uint4 for FP8 / int4 for BF16)
//   2. Optional fused winj gate (blocks LR..LR+HC-1 reuse L2-hot x == nrm)
//   3. Single-stream k_hc_combine_rmsnorm_from_sa (null-safe when next_norm=None)
// ============================================================================

DEV float fp8_e4m3_to_f32_v8(uint8_t u) {
  uint32_t s  = ((uint32_t)(u & 0x80u)) << 24;
  uint32_t em = (uint32_t)(u & 0x7Fu);
  float norm  = __uint_as_float(s | ((em << 20) + 0x3C000000u));
  float sub   = __uint_as_float(s | __float_as_uint((float)em * 0.001953125f));
  return (em >= 8u) ? norm : sub;
}

template <int M_FIXED>
__global__ __launch_bounds__(256, 4) void k_hc_down_fp8_with_gate_m(
    const __nv_bfloat16* __restrict__ x,    // [M_FIXED, K] (K % 16 == 0)
    const uint8_t* __restrict__ wd_fp8,     // [LR, K] OCP E4M3FN
    const float* __restrict__ wd_s,         // [LR]
    const __nv_bfloat16* __restrict__ winj, // [HC, K] or nullptr
    float* __restrict__ t2,                 // [M_FIXED, LR]
    float* __restrict__ sa,                 // [M_FIXED, HC] or nullptr
    int LR, int HC, int K, float inv_hc) {
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float sm[M_FIXED][8];

  if (blockIdx.x < LR) {
    int l = blockIdx.x;
    int nvec16 = K >> 4; // 512 vecs of 16 bytes -> 2 full iterations for 256 threads
    const uint4* wp = (const uint4*)(wd_fp8 + (size_t)l * K);
    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    #pragma unroll 2
    for (int v = tid; v < nvec16; v += 256) {
      uint4 wr = wp[v]; // 128-bit LDG.E.128: 16 FP8 weights in 1 instruction
      // First 8 weights (wr.x, wr.y)
      float fw0[8] = {
        fp8_e4m3_to_f32_v8((uint8_t)(wr.x & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.x >> 8) & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.x >> 16) & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.x >> 24) & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)(wr.y & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.y >> 8) & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.y >> 16) & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.y >> 24) & 0xFFu)),
      };
      #pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        int4 xr0 = __ldg(&((const int4*)(x + (size_t)m * K))[2 * v]);
        const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr0;
        acc[m] = fmaf(fw0[0], __bfloat162float(xb[0].x), acc[m]);
        acc[m] = fmaf(fw0[1], __bfloat162float(xb[0].y), acc[m]);
        acc[m] = fmaf(fw0[2], __bfloat162float(xb[1].x), acc[m]);
        acc[m] = fmaf(fw0[3], __bfloat162float(xb[1].y), acc[m]);
        acc[m] = fmaf(fw0[4], __bfloat162float(xb[2].x), acc[m]);
        acc[m] = fmaf(fw0[5], __bfloat162float(xb[2].y), acc[m]);
        acc[m] = fmaf(fw0[6], __bfloat162float(xb[3].x), acc[m]);
        acc[m] = fmaf(fw0[7], __bfloat162float(xb[3].y), acc[m]);
      }
      // Second 8 weights (wr.z, wr.w)
      float fw1[8] = {
        fp8_e4m3_to_f32_v8((uint8_t)(wr.z & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.z >> 8) & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.z >> 16) & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.z >> 24) & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)(wr.w & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.w >> 8) & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.w >> 16) & 0xFFu)),
        fp8_e4m3_to_f32_v8((uint8_t)((wr.w >> 24) & 0xFFu)),
      };
      #pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        int4 xr1 = __ldg(&((const int4*)(x + (size_t)m * K))[2 * v + 1]);
        const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr1;
        acc[m] = fmaf(fw1[0], __bfloat162float(xb[0].x), acc[m]);
        acc[m] = fmaf(fw1[1], __bfloat162float(xb[0].y), acc[m]);
        acc[m] = fmaf(fw1[2], __bfloat162float(xb[1].x), acc[m]);
        acc[m] = fmaf(fw1[3], __bfloat162float(xb[1].y), acc[m]);
        acc[m] = fmaf(fw1[4], __bfloat162float(xb[2].x), acc[m]);
        acc[m] = fmaf(fw1[5], __bfloat162float(xb[2].y), acc[m]);
        acc[m] = fmaf(fw1[6], __bfloat162float(xb[3].x), acc[m]);
        acc[m] = fmaf(fw1[7], __bfloat162float(xb[3].y), acc[m]);
      }
    }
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
  } else if (winj != nullptr && sa != nullptr) {
    int c = blockIdx.x - LR;
    if (c >= HC) return;
    int nvec = K >> 3;
    const int4* wp = (const int4*)(winj + (size_t)c * K);
    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;
    for (int v = tid; v < nvec; v += 256) {
      int4 wi = wp[v];
      const __nv_bfloat162* wb = (const __nv_bfloat162*)&wi;
      #pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        int4 ni = __ldg(&((const int4*)(x + (size_t)m * K))[v]);
        const __nv_bfloat162* nb = (const __nv_bfloat162*)&ni;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          acc[m] += __bfloat162float(nb[i].x) * __bfloat162float(wb[i].x)
                  + __bfloat162float(nb[i].y) * __bfloat162float(wb[i].y);
      }
    }
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      float ws = warp_sum_float(acc[m]);
      if (lane == 0) sm[m][warp] = ws;
    }
    __syncthreads();
    if (tid == 0) {
      #pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        float t = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) t += sm[m][w];
        sa[(size_t)m * HC + c] = 2.0f / (1.0f + expf(-t * inv_hc));
      }
    }
  }
}

template <int M_FIXED>
__global__ __launch_bounds__(256, 4) void k_hc_down_bf16_with_gate_m(
    const __nv_bfloat16* __restrict__ x,    // [M_FIXED, K]
    const __nv_bfloat16* __restrict__ wd,   // [LR, K]
    const __nv_bfloat16* __restrict__ winj, // [HC, K] or nullptr
    float* __restrict__ t2,                 // [M_FIXED, LR]
    float* __restrict__ sa,                 // [M_FIXED, HC] or nullptr
    int LR, int HC, int K, float inv_hc) {
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int nvec = K >> 3;
  __shared__ float sm[M_FIXED][8];

  bool is_gate = (blockIdx.x >= LR);
  if (is_gate && (winj == nullptr || sa == nullptr || (blockIdx.x - LR) >= HC)) return;
  const int4* wp = is_gate
      ? (const int4*)(winj + (size_t)(blockIdx.x - LR) * K)
      : (const int4*)(wd + (size_t)blockIdx.x * K);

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
      if (is_gate) sa[(size_t)m * HC + (blockIdx.x - LR)] = 2.0f / (1.0f + expf(-a));
      else         t2[(size_t)m * LR + blockIdx.x]        = a / (1.0f + expf(-a));
    }
  }
}

template <int M_FIXED>
__global__ __launch_bounds__(256, 4) void k_hc_up_fp8_lr256_m_v8(
    const float* __restrict__ t2,
    const uint8_t* __restrict__ wu_fp8,
    const float* __restrict__ wu_s,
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
    uint2 wr = ((const uint2*)(wu_fp8 + wrow * 256))[lane];
    float fw[8] = {
      fp8_e4m3_to_f32_v8((uint8_t)(wr.x & 0xFFu)),
      fp8_e4m3_to_f32_v8((uint8_t)((wr.x >> 8) & 0xFFu)),
      fp8_e4m3_to_f32_v8((uint8_t)((wr.x >> 16) & 0xFFu)),
      fp8_e4m3_to_f32_v8((uint8_t)((wr.x >> 24) & 0xFFu)),
      fp8_e4m3_to_f32_v8((uint8_t)(wr.y & 0xFFu)),
      fp8_e4m3_to_f32_v8((uint8_t)((wr.y >> 8) & 0xFFu)),
      fp8_e4m3_to_f32_v8((uint8_t)((wr.y >> 16) & 0xFFu)),
      fp8_e4m3_to_f32_v8((uint8_t)((wr.y >> 24) & 0xFFu)),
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
        total[m] += gate * __bfloat162float(__ldg(x + (size_t)m * HC * HS + wrow));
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
__global__ __launch_bounds__(256, 4) void k_hc_up_bf16_lr256_m_v8(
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
        total[m] += gate * __bfloat162float(__ldg(x + (size_t)m * HC * HS + wrow));
      }
    }
  }
  if (lane == 0) {
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m)
      out[(size_t)m * HS + jj] = __float2bfloat16(total[m] * inv_hc);
  }
}

// Null-safe fused combine + grouped_gemma_rmsnorm using precomputed sa[M, HC]
__global__ void k_hc_combine_rmsnorm_from_sa(
    const __nv_bfloat16* __restrict__ blk,    // [M, HS]
    const __nv_bfloat16* __restrict__ res,    // [M, HC*HS]
    const float* __restrict__ sa,             // [M, HC]
    const __nv_bfloat16* __restrict__ norm_w, // [HS] or [HC*HS] or nullptr
    __nv_bfloat16* __restrict__ out_res,      // [M, HC*HS]
    __nv_bfloat16* __restrict__ out_normed,   // [M, HC*HS] or nullptr
    int HC, int HS, float eps, int nw_stride, int is_gemma) {
  int r = blockIdx.x, c = blockIdx.y;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float a = sa[(size_t)r * HC + c];
  size_t off_c = (size_t)r * (size_t)(HC * HS) + (size_t)c * HS + (size_t)tid * 8;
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
    float xr = __bfloat162float(o_res[i].x), yr = __bfloat162float(o_res[i].y);
    of[2 * i] = xr; of[2 * i + 1] = yr;
    ss += xr * xr + yr * yr;
  }
  *(int4*)(out_res + off_c) = *(const int4*)o_res;
  if (out_normed == nullptr || norm_w == nullptr) return;

  __shared__ float sm[8]; __shared__ float s_inv_rms;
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
    o_nrm[i] = __floats2bfloat162_rn(of[2 * i] * inv_rms * wx, of[2 * i + 1] * inv_rms * wy);
  }
  *(int4*)(out_normed + off_c) = *(const int4*)o_nrm;
}

extern "C" {

int hc_down_bf16_v8(const void* x, const void* wd, const void* winj,
                    float* t2, float* sa, int rows, int LR, int HC, int K,
                    float inv_hc, cudaStream_t stream) {
  if (HC != 4 || LR != 256 || K != HC * 2048 || (K & 15) != 0) return -1;
  int gd = (winj != nullptr && sa != nullptr) ? (LR + HC) : LR;
  for (int r0 = 0; r0 < rows; r0 += 4) {
    int m = (rows - r0 >= 4) ? 4 : (rows - r0);
    const auto* xp = (const __nv_bfloat16*)x + (size_t)r0 * K;
    float* t2p = t2 + (size_t)r0 * LR;
    float* sap = sa ? (sa + (size_t)r0 * HC) : nullptr;
    if      (m == 4) k_hc_down_bf16_with_gate_m<4><<<gd, 256, 0, stream>>>(xp, (const __nv_bfloat16*)wd, (const __nv_bfloat16*)winj, t2p, sap, LR, HC, K, inv_hc);
    else if (m == 3) k_hc_down_bf16_with_gate_m<3><<<gd, 256, 0, stream>>>(xp, (const __nv_bfloat16*)wd, (const __nv_bfloat16*)winj, t2p, sap, LR, HC, K, inv_hc);
    else if (m == 2) k_hc_down_bf16_with_gate_m<2><<<gd, 256, 0, stream>>>(xp, (const __nv_bfloat16*)wd, (const __nv_bfloat16*)winj, t2p, sap, LR, HC, K, inv_hc);
    else             k_hc_down_bf16_with_gate_m<1><<<gd, 256, 0, stream>>>(xp, (const __nv_bfloat16*)wd, (const __nv_bfloat16*)winj, t2p, sap, LR, HC, K, inv_hc);
  }
  return 0;
}

int hc_down_fp8_v8(const void* x, const void* wd_fp8, const float* wd_s,
                   const void* winj, float* t2, float* sa, int rows,
                   int LR, int HC, int K, float inv_hc, cudaStream_t stream) {
  if (HC != 4 || LR != 256 || K != HC * 2048 || (K & 15) != 0) return -1;
  int gd = (winj != nullptr && sa != nullptr) ? (LR + HC) : LR;
  for (int r0 = 0; r0 < rows; r0 += 4) {
    int m = (rows - r0 >= 4) ? 4 : (rows - r0);
    const auto* xp = (const __nv_bfloat16*)x + (size_t)r0 * K;
    float* t2p = t2 + (size_t)r0 * LR;
    float* sap = sa ? (sa + (size_t)r0 * HC) : nullptr;
    if      (m == 4) k_hc_down_fp8_with_gate_m<4><<<gd, 256, 0, stream>>>(xp, (const uint8_t*)wd_fp8, wd_s, (const __nv_bfloat16*)winj, t2p, sap, LR, HC, K, inv_hc);
    else if (m == 3) k_hc_down_fp8_with_gate_m<3><<<gd, 256, 0, stream>>>(xp, (const uint8_t*)wd_fp8, wd_s, (const __nv_bfloat16*)winj, t2p, sap, LR, HC, K, inv_hc);
    else if (m == 2) k_hc_down_fp8_with_gate_m<2><<<gd, 256, 0, stream>>>(xp, (const uint8_t*)wd_fp8, wd_s, (const __nv_bfloat16*)winj, t2p, sap, LR, HC, K, inv_hc);
    else             k_hc_down_fp8_with_gate_m<1><<<gd, 256, 0, stream>>>(xp, (const uint8_t*)wd_fp8, wd_s, (const __nv_bfloat16*)winj, t2p, sap, LR, HC, K, inv_hc);
  }
  return 0;
}

int hc_up_bf16_v8(const float* t2, const void* wu, const void* x, void* out,
                  int rows, int LR, int HC, int HS, float inv_hc, cudaStream_t stream) {
  if (HC != 4 || HS != 2048 || LR != 256) return -1;
  int gd = (HS + 7) / 8;
  for (int r0 = 0; r0 < rows; r0 += 4) {
    int m = (rows - r0 >= 4) ? 4 : (rows - r0);
    const float* t2p = t2 + (size_t)r0 * LR;
    const auto* xp   = (const __nv_bfloat16*)x + (size_t)r0 * HC * HS;
    auto* op         = (__nv_bfloat16*)out + (size_t)r0 * HS;
    if      (m == 4) k_hc_up_bf16_lr256_m_v8<4><<<gd, 256, 0, stream>>>(t2p, (const __nv_bfloat16*)wu, xp, op, HC, HS, inv_hc);
    else if (m == 3) k_hc_up_bf16_lr256_m_v8<3><<<gd, 256, 0, stream>>>(t2p, (const __nv_bfloat16*)wu, xp, op, HC, HS, inv_hc);
    else if (m == 2) k_hc_up_bf16_lr256_m_v8<2><<<gd, 256, 0, stream>>>(t2p, (const __nv_bfloat16*)wu, xp, op, HC, HS, inv_hc);
    else             k_hc_up_bf16_lr256_m_v8<1><<<gd, 256, 0, stream>>>(t2p, (const __nv_bfloat16*)wu, xp, op, HC, HS, inv_hc);
  }
  return 0;
}

int hc_up_fp8_v8(const float* t2, const void* wu_fp8, const float* wu_s,
                 const void* x, void* out, int rows, int LR, int HC, int HS,
                 float inv_hc, cudaStream_t stream) {
  if (HC != 4 || HS != 2048 || LR != 256) return -1;
  int gd = (HS + 7) / 8;
  for (int r0 = 0; r0 < rows; r0 += 4) {
    int m = (rows - r0 >= 4) ? 4 : (rows - r0);
    const float* t2p = t2 + (size_t)r0 * LR;
    const auto* xp   = (const __nv_bfloat16*)x + (size_t)r0 * HC * HS;
    auto* op         = (__nv_bfloat16*)out + (size_t)r0 * HS;
    if      (m == 4) k_hc_up_fp8_lr256_m_v8<4><<<gd, 256, 0, stream>>>(t2p, (const uint8_t*)wu_fp8, wu_s, xp, op, HC, HS, inv_hc);
    else if (m == 3) k_hc_up_fp8_lr256_m_v8<3><<<gd, 256, 0, stream>>>(t2p, (const uint8_t*)wu_fp8, wu_s, xp, op, HC, HS, inv_hc);
    else if (m == 2) k_hc_up_fp8_lr256_m_v8<2><<<gd, 256, 0, stream>>>(t2p, (const uint8_t*)wu_fp8, wu_s, xp, op, HC, HS, inv_hc);
    else             k_hc_up_fp8_lr256_m_v8<1><<<gd, 256, 0, stream>>>(t2p, (const uint8_t*)wu_fp8, wu_s, xp, op, HC, HS, inv_hc);
  }
  return 0;
}

int hc_combine_rmsnorm_from_sa_v8(const void* blk, const void* res, const float* sa,
                                  const void* norm_w, void* out_res, void* out_normed,
                                  int rows, int HC, int HS, float eps,
                                  int nw_stride, int is_gemma, cudaStream_t stream) {
  if (HC != 4 || HS != 2048) return -1;
  k_hc_combine_rmsnorm_from_sa<<<dim3(rows, HC), 256, 0, stream>>>(
      (const __nv_bfloat16*)blk, (const __nv_bfloat16*)res, sa,
      (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out_res,
      (__nv_bfloat16*)out_normed, HC, HS, eps, nw_stride, is_gemma);
  return 0;
}

} // extern "C"
