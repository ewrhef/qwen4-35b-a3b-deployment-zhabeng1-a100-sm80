// /opt/sglang_a100/qwen4_sm80_ops_v3.cu
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#define DEV __device__ __forceinline__

DEV int warp_sum_int(int v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

DEV float warp_sum_float(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

DEV uint32_t float_to_ord_u32(float x) {
  if (isnan(x)) return 0u;
  if (x == 0.0f) x = 0.0f;
  uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

template <typename LogitT>
DEV float load_logit_as_f32(const LogitT* p, size_t idx);
template <> DEV float load_logit_as_f32<float>(const float* p, size_t idx) { return p[idx]; }
template <> DEV float load_logit_as_f32<__nv_bfloat16>(const __nv_bfloat16* p, size_t idx) {
  return __bfloat162float(p[idx]);
}

// ============================================================================
// 1. Zero-VRAM Deterministic Top-K (Prefill & Decode)
// ============================================================================
template <typename LogitT>
__global__ void k_qsa_det_topk(
    const LogitT* __restrict__ logits,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ lengths,
    int32_t* __restrict__ out,
    int rows, int stride, int topk, int desc_order) {
  int r = blockIdx.x;
  if (r >= rows) return;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int start = starts ? starts[r] : 0;
  int len = lengths[r];
  if (start < 0) start = 0;
  if (start + len > stride) len = stride - start;

  int32_t* out_row = out + (size_t)r * topk;
  if (len <= 0) {
    for (int i = tid; i < topk; i += 256) out_row[i] = -1;
    return;
  }
  if (len <= topk) {
    for (int i = tid; i < topk; i += 256)
      out_row[i] = (i < len) ? (desc_order ? (len - 1 - i) : i) : -1;
    return;
  }

  __shared__ int hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem, s_out_pos, s_eq_used, warp_eq[8], warp_take[8];

  uint32_t prefix = 0u, mask = 0u;
  int rem = topk;
  size_t row_base = (size_t)r * stride + (size_t)start;

  for (int pass = 0; pass < 4; ++pass) {
    int shift = 24 - pass * 8;
    hist[tid] = 0;
    __syncthreads();
    for (int j = tid; j < len; j += 256) {
      uint32_t k = float_to_ord_u32(load_logit_as_f32<LogitT>(logits, row_base + j));
      if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
    }
    __syncthreads();
    if (tid == 0) {
      int acc = 0, chosen = 0;
      for (int b = 255; b >= 0; --b) {
        int c = hist[b];
        if (acc + c >= rem) { chosen = b; break; }
        acc += c;
      }
      s_prefix = prefix | ((uint32_t)chosen << shift);
      s_rem = rem - acc;
    }
    __syncthreads();
    prefix = s_prefix; rem = s_rem; mask |= (255u << shift);
  }

  uint32_t thresh = prefix;
  int need_eq = rem;
  if (tid == 0) { s_out_pos = 0; s_eq_used = 0; }
  __syncthreads();

  for (int base = 0; base < len; base += 256) {
    int j = base + tid;
    uint32_t k = (j < len) ? float_to_ord_u32(load_logit_as_f32<LogitT>(logits, row_base + j)) : 0u;
    bool is_gt = (j < len) && (k > thresh);
    bool is_eq = (j < len) && (k == thresh);

    uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
    int eq_lane_pre = __popc(eq_mask & ((1u << lane) - 1u));
    if (lane == 0) warp_eq[warp] = __popc(eq_mask);
    __syncthreads();
    int eq_warp_pre = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { if (w < warp) eq_warp_pre += warp_eq[w]; }
    bool take = is_gt || (is_eq && (s_eq_used + eq_warp_pre + eq_lane_pre < need_eq));

    uint32_t take_mask = __ballot_sync(0xffffffffu, take);
    int take_lane_pre = __popc(take_mask & ((1u << lane) - 1u));
    if (lane == 0) warp_take[warp] = __popc(take_mask);
    __syncthreads();
    int take_warp_pre = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { if (w < warp) take_warp_pre += warp_take[w]; }
    if (take) {
      int pos_out = s_out_pos + take_warp_pre + take_lane_pre;
      if (pos_out < topk) out_row[desc_order ? (topk - 1 - pos_out) : pos_out] = j;
    }
    __syncthreads();
    if (tid == 0) {
      int teq = 0, ttake = 0;
      #pragma unroll
      for (int w = 0; w < 8; ++w) { teq += warp_eq[w]; ttake += warp_take[w]; }
      s_eq_used += teq; s_out_pos += ttake;
    }
    __syncthreads();
    if (s_out_pos >= topk) break;
  }
}

// ============================================================================
// 2. Zero-Barrier Group-64 BF16 -> INT8 Activation Quantizer
// ============================================================================
__global__ void k_quant_bf16_g64(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int K) {
  int r = blockIdx.y;
  int col0 = blockIdx.x * (blockDim.x * 8) + threadIdx.x * 8;
  bool valid = (col0 < K);

  float v[8];
  float mx = 0.0f;
  if (valid) {
    int4 raw = *(const int4*)(x + (size_t)r * K + col0);
    const __nv_bfloat16* bp = (const __nv_bfloat16*)&raw;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = __bfloat162float(bp[i]);
      mx = fmaxf(mx, fabsf(v[i]));
    }
  }
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));

  if (valid) {
    float sc = fmaxf(mx / 127.0f, 1e-8f);
    float inv = 1.0f / sc;
    int8_t q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int qi = __float2int_rn(v[i] * inv);
      q[i] = (int8_t)max(-127, min(127, qi));
    }
    *(int2*)(xq + (size_t)r * K + col0) = *(const int2*)q;
    if ((threadIdx.x & 7) == 0) {
      xs[(size_t)r * (K >> 6) + (col0 >> 6)] = sc;
    }
  }
}

// ============================================================================
// 3. Zero-Barrier SM80 MoE Group-64 __dp4a for 1 <= M <= 8
// ============================================================================
DEV int read_topk_id(const void* ptr, int idx, int is_i64) {
  return is_i64 ? (int)((const int64_t*)ptr)[idx] : ((const int32_t*)ptr)[idx];
}
DEV float read_topk_w(const void* ptr, int idx, int is_bf16) {
  return is_bf16 ? __bfloat162float(((const __nv_bfloat16*)ptr)[idx]) : ((const float*)ptr)[idx];
}

__global__ __launch_bounds__(256, 4) void k_moe_gate_up_g64(
    const int8_t* __restrict__ xq,
    const float* __restrict__ xs,
    const int8_t* __restrict__ w13,
    const float* __restrict__ w13s_f32,
    const void* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ h,
    int ids_is_i64) {
  int pair = blockIdx.y;
  int m = pair >> 3;
  int e = read_topk_id(topk_ids, pair, ids_is_i64);
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int row_g = blockIdx.x * 8 + warp;

  const int4* xp  = (const int4*)(xq + (size_t)m * 2048);
  const float* xsp = xs + (size_t)m * 32;
  const int4* wgp = (const int4*)(w13 + ((size_t)e * 1024 + row_g) * 2048);
  const int4* wup = (const int4*)(w13 + ((size_t)e * 1024 + 512 + row_g) * 2048);

  float fg = 0.0f, fu = 0.0f;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    int v0 = half * 64 + lane;
    int v1 = v0 + 32;
    int4 xv0 = __ldg(&xp[v0]), xv1 = __ldg(&xp[v1]);
    int4 wg0 = wgp[v0],        wg1 = wgp[v1];
    int4 wu0 = wup[v0],        wu1 = wup[v1];
    float sc0 = __ldg(&xsp[v0 >> 2]);
    float sc1 = __ldg(&xsp[v1 >> 2]);

    int ag0 = 0, au0 = 0, ag1 = 0, au1 = 0;
    ag0 = __dp4a(wg0.x, xv0.x, ag0); ag0 = __dp4a(wg0.y, xv0.y, ag0);
    ag0 = __dp4a(wg0.z, xv0.z, ag0); ag0 = __dp4a(wg0.w, xv0.w, ag0);
    au0 = __dp4a(wu0.x, xv0.x, au0); au0 = __dp4a(wu0.y, xv0.y, au0);
    au0 = __dp4a(wu0.z, xv0.z, au0); au0 = __dp4a(wu0.w, xv0.w, au0);

    ag1 = __dp4a(wg1.x, xv1.x, ag1); ag1 = __dp4a(wg1.y, xv1.y, ag1);
    ag1 = __dp4a(wg1.z, xv1.z, ag1); ag1 = __dp4a(wg1.w, xv1.w, ag1);
    au1 = __dp4a(wu1.x, xv1.x, au1); au1 = __dp4a(wu1.y, xv1.y, au1);
    au1 = __dp4a(wu1.z, xv1.z, au1); au1 = __dp4a(wu1.w, xv1.w, au1);

    fg = fmaf((float)ag0, sc0, fg);
    fg = fmaf((float)ag1, sc1, fg);
    fu = fmaf((float)au0, sc0, fu);
    fu = fmaf((float)au1, sc1, fu);
  }
  fg = warp_sum_float(fg);
  fu = warp_sum_float(fu);
  if (lane == 0) {
    float g = fg * w13s_f32[(size_t)e * 1024 + row_g];
    float u = fu * w13s_f32[(size_t)e * 1024 + 512 + row_g];
    h[(size_t)pair * 512 + row_g] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
  }
}

__global__ __launch_bounds__(256, 4) void k_moe_down_g64(
    const int8_t* __restrict__ hq,
    const float* __restrict__ hs,
    const int8_t* __restrict__ w2,
    const float* __restrict__ w2s_f32,
    const void* __restrict__ topk_ids,
    const void* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ out,
    int ids_is_i64, int tw_is_bf16) {
  int m = blockIdx.y;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int row = blockIdx.x * 8 + warp;

  __shared__ int se[8];
  __shared__ float stw[8];
  if (tid < 8) {
    se[tid]  = read_topk_id(topk_ids, m * 8 + tid, ids_is_i64);
    stw[tid] = read_topk_w(topk_w, m * 8 + tid, tw_is_bf16);
  }
  __syncthreads();

  const int4* hp = (const int4*)(hq + (size_t)m * 8 * 512);
  const float* hsp = hs + (size_t)m * 8 * 8;

  float acc = 0.0f;
  #pragma unroll
  for (int b = 0; b < 2; ++b) {
    int s0 = b * 4;
    size_t r0 = (size_t)se[s0 + 0] * 2048 + row;
    size_t r1 = (size_t)se[s0 + 1] * 2048 + row;
    size_t r2 = (size_t)se[s0 + 2] * 2048 + row;
    size_t r3 = (size_t)se[s0 + 3] * 2048 + row;
    int4 wv0 = ((const int4*)(w2 + r0 * 512))[lane];
    int4 wv1 = ((const int4*)(w2 + r1 * 512))[lane];
    int4 wv2 = ((const int4*)(w2 + r2 * 512))[lane];
    int4 wv3 = ((const int4*)(w2 + r3 * 512))[lane];

    int4 hv0 = __ldg(&hp[(s0 + 0) * 32 + lane]);
    int4 hv1 = __ldg(&hp[(s0 + 1) * 32 + lane]);
    int4 hv2 = __ldg(&hp[(s0 + 2) * 32 + lane]);
    int4 hv3 = __ldg(&hp[(s0 + 3) * 32 + lane]);

    int g_sub = lane >> 2;
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    a0 = __dp4a(wv0.x, hv0.x, a0); a0 = __dp4a(wv0.y, hv0.y, a0);
    a0 = __dp4a(wv0.z, hv0.z, a0); a0 = __dp4a(wv0.w, hv0.w, a0);
    a1 = __dp4a(wv1.x, hv1.x, a1); a1 = __dp4a(wv1.y, hv1.y, a1);
    a1 = __dp4a(wv1.z, hv1.z, a1); a1 = __dp4a(wv1.w, hv1.w, a1);
    a2 = __dp4a(wv2.x, hv2.x, a2); a2 = __dp4a(wv2.y, hv2.y, a2);
    a2 = __dp4a(wv2.z, hv2.z, a2); a2 = __dp4a(wv2.w, hv2.w, a2);
    a3 = __dp4a(wv3.x, hv3.x, a3); a3 = __dp4a(wv3.y, hv3.y, a3);
    a3 = __dp4a(wv3.z, hv3.z, a3); a3 = __dp4a(wv3.w, hv3.w, a3);

    float f0 = warp_sum_float((float)a0 * __ldg(&hsp[(s0 + 0) * 8 + g_sub]));
    float f1 = warp_sum_float((float)a1 * __ldg(&hsp[(s0 + 1) * 8 + g_sub]));
    float f2 = warp_sum_float((float)a2 * __ldg(&hsp[(s0 + 2) * 8 + g_sub]));
    float f3 = warp_sum_float((float)a3 * __ldg(&hsp[(s0 + 3) * 8 + g_sub]));
    if (lane == 0) {
      acc += f0 * w2s_f32[r0] * stw[s0 + 0];
      acc += f1 * w2s_f32[r1] * stw[s0 + 1];
      acc += f2 * w2s_f32[r2] * stw[s0 + 2];
      acc += f3 * w2s_f32[r3] * stw[s0 + 3];
    }
  }
  if (lane == 0) out[(size_t)m * 2048 + row] = __float2bfloat16(acc);
}

// ============================================================================
// 4. Zero-Barrier, L1-Cached Group-64 Dense __dp4a GEMV/GEMM for 1 <= M <= 8
// ============================================================================
template <int M_FIXED, bool OUT_F32>
__global__ __launch_bounds__(256, 4) void k_dense_dp4a_g64(
    const int8_t* __restrict__ xq,
    const float* __restrict__ xs,
    const int8_t* __restrict__ w,
    const float* __restrict__ ws_f32,
    const __nv_bfloat16* __restrict__ bias,
    void* __restrict__ out,
    int M_rt, int N, int K) { // grid-stride over rows: block=256 (8 warps), 8 rows/block-iter
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int M = (M_FIXED > 0) ? M_FIXED : M_rt;
  int nvec = K >> 4;
  int ngroups = K >> 6;
  const int4* xp = (const int4*)xq;

  for (int r0 = blockIdx.x * 8; r0 < N; r0 += gridDim.x * 8) {
    int row = r0 + warp;
    if (row >= N) continue;
    const int4* wp = (const int4*)(w + (size_t)row * K);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int v = lane; v < nvec; v += 32) {
      int4 wv = wp[v];
      int g = v >> 2;
      if constexpr (M_FIXED > 0) {
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
          int4 xv = __ldg(&xp[(size_t)m * nvec + v]);
          int dp = 0;
          dp = __dp4a(wv.x, xv.x, dp); dp = __dp4a(wv.y, xv.y, dp);
          dp = __dp4a(wv.z, xv.z, dp); dp = __dp4a(wv.w, xv.w, dp);
          acc[m] = fmaf((float)dp, __ldg(&xs[(size_t)m * ngroups + g]), acc[m]);
        }
      } else {
        for (int m = 0; m < M; ++m) {
          int4 xv = __ldg(&xp[(size_t)m * nvec + v]);
          int dp = 0;
          dp = __dp4a(wv.x, xv.x, dp); dp = __dp4a(wv.y, xv.y, dp);
          dp = __dp4a(wv.z, xv.z, dp); dp = __dp4a(wv.w, xv.w, dp);
          acc[m] = fmaf((float)dp, __ldg(&xs[(size_t)m * ngroups + g]), acc[m]);
        }
      }
    }
    float wsc = ws_f32[row];
    float bval = bias ? __bfloat162float(bias[row]) : 0.0f;
    if constexpr (M_FIXED > 0) {
      #pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        float sum = warp_sum_float(acc[m]);
        if (lane == 0) {
          if constexpr (OUT_F32) ((float*)out)[(size_t)m * N + row] = sum * wsc + bval;
          else ((__nv_bfloat16*)out)[(size_t)m * N + row] = __float2bfloat16(sum * wsc + bval);
        }
      }
    } else {
      for (int m = 0; m < M; ++m) {
        float sum = warp_sum_float(acc[m]);
        if (lane == 0) {
          if constexpr (OUT_F32) ((float*)out)[(size_t)m * N + row] = sum * wsc + bval;
          else ((__nv_bfloat16*)out)[(size_t)m * N + row] = __float2bfloat16(sum * wsc + bval);
        }
      }
    }
  }
}


// ============================================================================
// 5. Deterministic BF16 GEMV for M==1 (torch.mm interception, small-N GEMMs)
//    warp per output row, lane-strided int4 (8 bf16) loads, fixed-order reduce
// ============================================================================
__global__ __launch_bounds__(256, 4) void k_bf16_gemv_m1(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
  // one block = 2 rows, 4 warps per row (K split 4), fixed-order smem reduce
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;      // 0..7
  int sub = warp & 3;               // K chunk
  int slot = warp >> 2;             // row slot 0..1
  int row = blockIdx.x * 2 + slot;
  __shared__ float sm[2][4];
  float acc = 0.0f;
  if (row < N) {
    int nv = K >> 3;                // int4 count
    int per = nv >> 2;              // per chunk
    const int4* wp = (const int4*)(w + (size_t)row * K);
    const int4* xp = (const int4*)x;
    for (int v = sub * per + lane; v < (sub + 1) * per; v += 32) {
      int4 wi = __ldg(&wp[v]);
      int4 xi = __ldg(&xp[v]);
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
  }
  if (lane == 0) sm[slot][sub] = acc;
  __syncthreads();
  if (threadIdx.x < 2) {
    float t = sm[threadIdx.x][0] + sm[threadIdx.x][1] + sm[threadIdx.x][2] + sm[threadIdx.x][3];
    int r = blockIdx.x * 2 + threadIdx.x;
    if (r < N) out[r] = __float2bfloat16(t);
  }
}

extern "C" {
int bf16_gemv_m1_forward(const void* x, const void* w, void* out, int N, int K, void* stream_) {
  if (N <= 0 || K <= 0) return 0;
  int blocks = (N + 1) / 2;
  k_bf16_gemv_m1<<<blocks, 256, 0, (cudaStream_t)stream_>>>(
      (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)out, N, K);
  return (int)cudaGetLastError();
}

}

extern "C" {

// ============================================================================
// 5. HyperConnection low-rank mix for 1 <= M <= 8 (two non-persistent kernels)
//    t = x @ wd^T ; t2 = silu(t/hc) ; acc = t2 @ wu^T ; out = sum_hc sigmoid(acc)*x_hc / hc
//    Bitwise deterministic (no atomics, fixed reduction order).
// ============================================================================
__global__ void k_hc_down(const __nv_bfloat16* __restrict__ x,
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

__global__ void k_hc_down_v2(const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ wd,
                             float* __restrict__ t2, int K, int LR, float inv_hc) {
  int r = blockIdx.x;
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int nl = warp >> 2;            // 0..1  (two n per block)
  int chunk = warp & 3;          // 0..3  K split
  int n = blockIdx.y * 2 + nl;
  if (n >= LR) return;
  int nv = K >> 3;               // int4 count per row
  int per = nv >> 2;             // per-chunk int4 count
  const int4* wv = (const int4*)(wd + (size_t)n * K);
  const int4* xv = (const int4*)(x + (size_t)r * K);
  float acc = 0.0f;
  for (int v = chunk * per + lane; v < (chunk + 1) * per; v += 32) {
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
  __shared__ float sm[2][4];
  if (lane == 0) sm[nl][chunk] = acc;
  __syncthreads();
  if (threadIdx.x < 2) {
    float t = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) t += sm[threadIdx.x][c];
    float a = t * inv_hc;
    t2[(size_t)r * LR + blockIdx.y * 2 + threadIdx.x] = a * (1.0f / (1.0f + expf(-a)));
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

__global__ void k_hc_up_v2(const float* __restrict__ t2,
                          const __nv_bfloat16* __restrict__ wu,
                          const __nv_bfloat16* __restrict__ x,
                          __nv_bfloat16* __restrict__ out,
                          int LR, int HC, int HS, float inv_hc) {
  int r = blockIdx.x;
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int jj = blockIdx.y * 8 + warp;
  if (jj >= HS) return;
  const float* t = t2 + (size_t)r * LR;
  int4 wv[4];
  float acc[4];
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < HC) {
      const int4* wp = (const int4*)(wu + ((size_t)(g * HS + jj)) * LR);
      wv[g] = __ldg(&wp[lane]);
    } else { wv[g] = make_int4(0,0,0,0); }
    acc[g] = 0.0f;
  }
  const float* tq = t + lane * 8;
  float4 a0 = *(const float4*)(tq);
  float4 a1 = *(const float4*)(tq + 4);
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < HC) {
      const __nv_bfloat162* b = (const __nv_bfloat162*)&wv[g];
      acc[g] = a0.x * __bfloat162float(b[0].x) + a0.y * __bfloat162float(b[0].y)
             + a0.z * __bfloat162float(b[1].x) + a0.w * __bfloat162float(b[1].y)
             + a1.x * __bfloat162float(b[2].x) + a1.y * __bfloat162float(b[2].y)
             + a1.z * __bfloat162float(b[3].x) + a1.w * __bfloat162float(b[3].y);
    }
  }
  float total = 0.0f;
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < HC) {
      float s = warp_sum_float(acc[g]);
      float gate = 1.0f / (1.0f + expf(-s));
      float xv = __bfloat162float(__ldg(x + (size_t)r * HC * HS + (size_t)g * HS + jj));
      total += gate * xv;
    }
  }
  if (lane == 0) out[(size_t)r * HS + jj] = __float2bfloat16(total * inv_hc);
}

int hc_mix_forward(const void* x, const void* wd, const void* wu, void* out, float* t2,
                   int rows, int HC, int HS, int LR, int K, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  size_t smem = 0;
  float inv = 1.0f / (float)HC;
  if (LR % 2 == 0 && (K >> 5) == ((K >> 5) / 4) * 4) {
    k_hc_down_v2<<<dim3(rows, (LR + 1) / 2), 256, 0, st>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)wd, t2, K, LR, inv);
  } else {
    k_hc_down<<<dim3(rows, (LR + 7) / 8), 256, 0, st>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)wd, t2, K, LR, inv, 8);
  }
  int jblk = (HS + 7) / 8;
  if (HC == 4 && LR == 256) {
    k_hc_up_v2<<<dim3(rows, jblk), 256, 0, st>>>(
        t2, (const __nv_bfloat16*)wu, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, LR, HC, HS, inv);
  } else {
    k_hc_up<<<dim3(rows, jblk), 256, 0, st>>>(
        t2, (const __nv_bfloat16*)wu, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, LR, HC, HS, inv);
  }
  return (int)cudaGetLastError();
}


int dense_dp4a_smallm_forward_f32(
    const void* x, const int8_t* w, const float* ws_f32, const void* bias_bf16,
    int8_t* xq, float* xs, float* out,
    int M, int N, int K, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  int qblocks = (K + 2047) / 2048;
  k_quant_bf16_g64<<<dim3(qblocks, M), 256, 0, st>>>((const __nv_bfloat16*)x, xq, xs, K);
  int blocks = (N + 7) / 8;
  if (blocks > 2048) blocks = 2048;
  const __nv_bfloat16* bptr = (const __nv_bfloat16*)bias_bf16;
  if (M == 1)      k_dense_dp4a_g64<1,true><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (void*)out, 1, N, K);
  else if (M == 2) k_dense_dp4a_g64<2,true><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (void*)out, 2, N, K);
  else if (M == 3) k_dense_dp4a_g64<3,true><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (void*)out, 3, N, K);
  else if (M == 4) k_dense_dp4a_g64<4,true><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (void*)out, 4, N, K);
  else if (M == 5) k_dense_dp4a_g64<5,true><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (void*)out, 5, N, K);
  else if (M == 6) k_dense_dp4a_g64<6,true><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (void*)out, 6, N, K);
  else             k_dense_dp4a_g64<0,true><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (void*)out, M, N, K);
  return (int)cudaGetLastError();
}


int qsa_det_topk_f32(const void* logits, const int32_t* starts, const int32_t* lengths,
                     int32_t* out, int rows, int stride, int topk, int desc_order, void* stream_) {
  if (rows <= 0) return 0;
  k_qsa_det_topk<float><<<rows, 256, 0, (cudaStream_t)stream_>>>(
      (const float*)logits, starts, lengths, out, rows, stride, topk, desc_order);
  return (int)cudaGetLastError();
}

int qsa_det_topk_bf16(const void* logits, const int32_t* starts, const int32_t* lengths,
                      int32_t* out, int rows, int stride, int topk, int desc_order, void* stream_) {
  if (rows <= 0) return 0;
  k_qsa_det_topk<__nv_bfloat16><<<rows, 256, 0, (cudaStream_t)stream_>>>(
      (const __nv_bfloat16*)logits, starts, lengths, out, rows, stride, topk, desc_order);
  return (int)cudaGetLastError();
}

int moe_dp4a_smallm_forward(
    const void* x, const int8_t* w13, const float* w13s_f32,
    const int8_t* w2, const float* w2s_f32,
    const void* topk_ids, const void* topk_w,
    int8_t* xq, float* xs, void* h_bf16, int8_t* hq, float* hs, void* out,
    int M, int ids_is_i64, int tw_is_bf16, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  k_quant_bf16_g64<<<dim3(1, M), 256, 0, st>>>((const __nv_bfloat16*)x, xq, xs, 2048);
  k_moe_gate_up_g64<<<dim3(64, M * 8), 256, 0, st>>>(
      xq, xs, w13, w13s_f32, topk_ids, (__nv_bfloat16*)h_bf16, ids_is_i64);
  k_quant_bf16_g64<<<dim3(1, M * 8), 64, 0, st>>>((const __nv_bfloat16*)h_bf16, hq, hs, 512);
  k_moe_down_g64<<<dim3(256, M), 256, 0, st>>>(
      hq, hs, w2, w2s_f32, topk_ids, topk_w, (__nv_bfloat16*)out, ids_is_i64, tw_is_bf16);
  return (int)cudaGetLastError();
}

int dense_dp4a_smallm_forward(
    const void* x, const int8_t* w, const float* ws_f32, const void* bias_bf16,
    int8_t* xq, float* xs, void* out,
    int M, int N, int K, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  int qblocks = (K + 2047) / 2048;
  k_quant_bf16_g64<<<dim3(qblocks, M), 256, 0, st>>>((const __nv_bfloat16*)x, xq, xs, K);
  int blocks = (N + 7) / 8;
  int maxb = 2048;
  if (blocks > maxb) blocks = maxb;
  const __nv_bfloat16* bptr = (const __nv_bfloat16*)bias_bf16;
  if (M == 1)      k_dense_dp4a_g64<1,false><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (__nv_bfloat16*)out, 1, N, K);
  else if (M == 2) k_dense_dp4a_g64<2,false><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (__nv_bfloat16*)out, 2, N, K);
  else if (M == 3) k_dense_dp4a_g64<3,false><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (__nv_bfloat16*)out, 3, N, K);
  else if (M == 4) k_dense_dp4a_g64<4,false><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (__nv_bfloat16*)out, 4, N, K);
  else if (M == 5) k_dense_dp4a_g64<5,false><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (__nv_bfloat16*)out, 5, N, K);
  else if (M == 6) k_dense_dp4a_g64<6,false><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (__nv_bfloat16*)out, 6, N, K);
  else             k_dense_dp4a_g64<0,false><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bptr, (__nv_bfloat16*)out, M, N, K);
  return (int)cudaGetLastError();
}

// ============================================================================
// 6. HyperConnection combine, 4-branch split (bitwise identical to 1-CTA kernel)
//    a_c = 2*sigmoid(dot(normed, winj[c]) / HC)
//    out[r, c*HS+i] = residual + a_c * block_out[r, i]
//    Requires HS == 2048, HC == 4, rows <= 8 -> grid (rows, 4), block 256.
// ============================================================================
__global__ void k_hc_combine_branch(const __nv_bfloat16* __restrict__ blk,
                                    const __nv_bfloat16* __restrict__ res,
                                    const __nv_bfloat16* __restrict__ nrm,
                                    const __nv_bfloat16* __restrict__ winj,
                                    __nv_bfloat16* __restrict__ out,
                                    int HC, int HS, float inv_hc) {
  int r = blockIdx.x, c = blockIdx.y;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int row = HC * HS;                 // 8192
  int nvec = row >> 3;               // 1024 vecs of 8 bf16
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
      for (int i = 0; i < 4; ++i) {
        acc += __bfloat162float(nb[i].x) * __bfloat162float(wb[i].x)
             + __bfloat162float(nb[i].y) * __bfloat162float(wb[i].y);
      }
    }
  }
  acc = warp_sum_float(acc);
  __shared__ float sm[8];
  __shared__ float sa;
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
  int v2 = tid;                       // HS=2048 -> 256 vecs, one per thread
  const __nv_bfloat16* rp = res + (size_t)r * row + (size_t)c * HS + (size_t)v2 * 8;
  const __nv_bfloat16* bp = blk + (size_t)r * HS + (size_t)v2 * 8;
  __nv_bfloat16* op = out + (size_t)r * row + (size_t)c * HS + (size_t)v2 * 8;
  int4 rv = *(const int4*)rp;
  int4 bv = *(const int4*)bp;
  __nv_bfloat162* rb = (__nv_bfloat162*)&rv;
  const __nv_bfloat162* bb = (const __nv_bfloat162*)&bv;
  __nv_bfloat162 o[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float x = __bfloat162float(rb[i].x) + a * __bfloat162float(bb[i].x);
    float y = __bfloat162float(rb[i].y) + a * __bfloat162float(bb[i].y);
    o[i] = __floats2bfloat162_rn(x, y);
  }
  *(int4*)op = *(const int4*)o;
}

int hc_combine_forward(const void* block_out, const void* residual, const void* normed,
                       const void* inject_w, void* out, int rows, void* stream_) {
  if (rows <= 0) return 0;
  k_hc_combine_branch<<<dim3(rows, 4), 256, 0, (cudaStream_t)stream_>>>(
      (const __nv_bfloat16*)block_out, (const __nv_bfloat16*)residual,
      (const __nv_bfloat16*)normed, (const __nv_bfloat16*)inject_w,
      (__nv_bfloat16*)out, 4, 2048, 0.25f);
  return (int)cudaGetLastError();
}

} // extern "C"
