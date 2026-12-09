// /opt/sglang_a100/qwen4_sm80_ops_v5.cu
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#define DEV __device__ __forceinline__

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

template <typename LogitT> DEV float load_logit_as_f32(const LogitT* p, size_t idx);
template <> DEV float load_logit_as_f32<float>(const float* p, size_t idx) { return p[idx]; }
template <> DEV float load_logit_as_f32<__nv_bfloat16>(const __nv_bfloat16* p, size_t idx) {
  return __bfloat162float(p[idx]);
}

// ============================================================================
// 1. Zero-VRAM Deterministic Top-K
// ============================================================================
template <typename LogitT>
__global__ void k_qsa_det_topk(
    const LogitT* __restrict__ logits, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ lengths, int32_t* __restrict__ out,
    int rows, int stride, int topk, int desc_order) {
  int r = blockIdx.x;
  if (r >= rows) return;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int start = starts ? starts[r] : 0;
  int len = lengths[r];
  if (start < 0) start = 0;
  if (start + len > stride) len = stride - start;
  int32_t* out_row = out + (size_t)r * topk;
  if (len <= 0) { for (int i = tid; i < topk; i += 256) out_row[i] = -1; return; }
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
    hist[tid] = 0; __syncthreads();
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

  uint32_t thresh = prefix; int need_eq = rem;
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
// 2. Group-64 Helper & Standalone Quantizer
// ============================================================================
DEV void quant8_g64_in_warp(const __nv_bfloat16* ptr, int8_t* dst_q, float* dst_s, int tid_in_group) {
  int4 raw = *(const int4*)ptr;
  const __nv_bfloat16* bp = (const __nv_bfloat16*)&raw;
  float v[8], mx = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] = __bfloat162float(bp[i]); mx = fmaxf(mx, fabsf(v[i])); }
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  float sc = fmaxf(mx / 127.0f, 1e-8f), inv = 1.0f / sc;
  alignas(8) int8_t q[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = __float2int_rn(v[i] * inv);
    q[i] = (int8_t)max(-127, min(127, qi));
  }
  *(int2*)dst_q = *(const int2*)q;
  if (tid_in_group == 0) *dst_s = sc;
}

__global__ void k_quant_bf16_g64(
    const __nv_bfloat16* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xs, int K) {
  int r = blockIdx.y;
  int col0 = blockIdx.x * (blockDim.x * 8) + threadIdx.x * 8;
  bool valid = (col0 < K);
  float v[8], mx = 0.0f;
  if (valid) {
    int4 raw = *(const int4*)(x + (size_t)r * K + col0);
    const __nv_bfloat16* bp = (const __nv_bfloat16*)&raw;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = __bfloat162float(bp[i]); mx = fmaxf(mx, fabsf(v[i])); }
  }
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  if (valid) {
    float sc = fmaxf(mx / 127.0f, 1e-8f), inv = 1.0f / sc;
    alignas(8) int8_t q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = (int8_t)max(-127, min(127, __float2int_rn(v[i] * inv)));
    *(int2*)(xq + (size_t)r * K + col0) = *(const int2*)q;
    if ((threadIdx.x & 7) == 0) xs[(size_t)r * (K >> 6) + (col0 >> 6)] = sc;
  }
}

// ============================================================================
// 3. W4A8 Group-64 Core Dot-Product Primitive (16 weights in uint2 x 16 acts in int4)
//    Packing: pw.x low nibbles = u[0..3], high nibbles = u[4..7];
//             pw.y low nibbles = u[8..11], high nibbles = u[12..15], where u = s4 + 8 in [0..15].
// ============================================================================
DEV int dp4a_w4a8_16(uint2 pw, int4 xv) {
  // u4 = s4 + 8.  __vsub4 subtracts 8 from each packed byte in one SIMD op,
  // recovering the signed int4 values without any xsum correction pass.
  int lo_x = (int)__vsub4(pw.x & 0x0f0f0f0fu, 0x08080808u);
  int hi_x = (int)__vsub4((pw.x >> 4) & 0x0f0f0f0fu, 0x08080808u);
  int lo_y = (int)__vsub4(pw.y & 0x0f0f0f0fu, 0x08080808u);
  int hi_y = (int)__vsub4((pw.y >> 4) & 0x0f0f0f0fu, 0x08080808u);
  int dp = 0;
  dp = __dp4a(lo_x, xv.x, dp);
  dp = __dp4a(hi_x, xv.y, dp);
  dp = __dp4a(lo_y, xv.z, dp);
  dp = __dp4a(hi_y, xv.w, dp);
  return dp;
}

DEV int read_topk_id(const void* ptr, int idx, int is_i64) {
  return is_i64 ? (int)((const int64_t*)ptr)[idx] : ((const int32_t*)ptr)[idx];
}
DEV float read_topk_w(const void* ptr, int idx, int is_bf16) {
  return is_bf16 ? __bfloat162float(((const __nv_bfloat16*)ptr)[idx]) : ((const float*)ptr)[idx];
}

// Fused 1-barrier SMEM quant + W4A8 Gate+Up for 1 <= M <= 8 (K=2048, I=512)
__global__ __launch_bounds__(256, 4) void k_moe_w4a8_gate_up_fused(
    const __nv_bfloat16* __restrict__ x,      // [M, 2048]
    const uint2* __restrict__ w13_u4,         // [256, 1024, 128] (128 uint2 = 2048 weights)
    const __nv_bfloat16* __restrict__ w13_gs, // [256, 1024, 32]  (Group-64 bf16 scales)
    const void* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ h,
    int M, int ids_is_i64) { // grid=(64, M*8), block=256
  __shared__ alignas(16) int8_t sx[2048];
  __shared__ float sxs[32];

  int pair = blockIdx.y;
  int m = pair >> 3;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  // Quantize token `m` in 1-barrier SMEM prologue (256 threads x 8 bf16 = 2048!)
  quant8_g64_in_warp(x + (size_t)m * 2048 + tid * 8, sx + tid * 8, &sxs[tid >> 3], tid & 7);
  __syncthreads();

  int e = read_topk_id(topk_ids, pair, ids_is_i64);
  int row_g = blockIdx.x * 8 + warp; // 0..511
  size_t r_gate = (size_t)e * 1024 + row_g;
  size_t r_up   = r_gate + 512;

  const int4* xp = (const int4*)sx; // 128 int4s
  const uint2* wgp = w13_u4 + r_gate * 128;
  const uint2* wup = w13_u4 + r_up   * 128;
  const __nv_bfloat16* gsg = w13_gs + r_gate * 32;
  const __nv_bfloat16* gsu = w13_gs + r_up   * 32;

  float fg = 0.0f, fu = 0.0f;
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    int v = c * 32 + lane;
    int g = v >> 2;
    int4 xv = xp[v];
    uint2 pwg = wgp[v];
    uint2 pwu = wup[v];
    float xs_g = sxs[g];
    fg = fmaf((float)dp4a_w4a8_16(pwg, xv), __bfloat162float(gsg[g]) * xs_g, fg);
    fu = fmaf((float)dp4a_w4a8_16(pwu, xv), __bfloat162float(gsu[g]) * xs_g, fu);
  }
  fg = warp_sum_float(fg);
  fu = warp_sum_float(fu);
  if (lane == 0) {
    h[(size_t)pair * 512 + row_g] = __float2bfloat16((fg / (1.0f + expf(-fg))) * fu);
  }
}

// Global-xq W4A8 Gate+Up for 9 <= M <= 32 (e.g. C16 M=16!)
__global__ __launch_bounds__(256, 4) void k_moe_w4a8_gate_up_gmem(
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const uint2* __restrict__ w13_u4, const __nv_bfloat16* __restrict__ w13_gs,
    const void* __restrict__ topk_ids, __nv_bfloat16* __restrict__ h, int ids_is_i64) {
  int pair = blockIdx.y;
  int m = pair >> 3;
  int e = read_topk_id(topk_ids, pair, ids_is_i64);
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int row_g = blockIdx.x * 8 + warp;
  size_t r_gate = (size_t)e * 1024 + row_g, r_up = r_gate + 512;

  const int4* xp = (const int4*)(xq + (size_t)m * 2048);
  const float* xsp = xs + (size_t)m * 32;
  const uint2* wgp = w13_u4 + r_gate * 128;
  const uint2* wup = w13_u4 + r_up   * 128;
  const __nv_bfloat16* gsg = w13_gs + r_gate * 32;
  const __nv_bfloat16* gsu = w13_gs + r_up   * 32;

  float fg = 0.0f, fu = 0.0f;
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    int v = c * 32 + lane;
    int g = v >> 2;
    int4 xv = __ldg(&xp[v]);
    float xs_g = __ldg(&xsp[g]);
    fg = fmaf((float)dp4a_w4a8_16(wgp[v], xv), __bfloat162float(gsg[g]) * xs_g, fg);
    fu = fmaf((float)dp4a_w4a8_16(wup[v], xv), __bfloat162float(gsu[g]) * xs_g, fu);
  }
  fg = warp_sum_float(fg);
  fu = warp_sum_float(fu);
  if (lane == 0) h[(size_t)pair * 512 + row_g] = __float2bfloat16((fg / (1.0f + expf(-fg))) * fu);
}

// W4A8 Down + Weighted Deterministic Reduce for 1 <= M <= 32 (I=512 -> 32 uint2s, 1 per lane!)
// Fuses h[m, 8, 512] quantization right into 1-barrier SMEM prologue (eliminates k_quant_h launch!)
__global__ __launch_bounds__(256, 4) void k_moe_w4a8_down_fused(
    const __nv_bfloat16* __restrict__ h,     // [M*8, 512]
    const uint2* __restrict__ w2_u4,         // [256, 2048, 32] (32 uint2 = 512 weights!)
    const __nv_bfloat16* __restrict__ w2_gs, // [256, 2048, 8]  (Group-64 bf16 scales)
    const void* __restrict__ topk_ids,
    const void* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ out,
    int ids_is_i64, int tw_is_bf16) { // grid=(256, M), block=256
  __shared__ alignas(16) int8_t shq[8 * 512]; // 4 KB
  __shared__ float shs[8 * 8];
  __shared__ int se[8];
  __shared__ float stw[8];

  int m = blockIdx.y;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  // 256 threads * 2 iterations * 8 bf16 = 4096 bf16s (all 8 expert slots quantized in 1 barrier!)
  #pragma unroll
  for (int it = 0; it < 2; ++it) {
    int idx8 = it * 256 + tid; // 0..511 (each covers 8 bf16s -> 512*8 = 4096 = 8*512)
    quant8_g64_in_warp(
        h + ((size_t)m * 8 * 512) + idx8 * 8,
        shq + idx8 * 8,
        &shs[idx8 >> 3],
        tid & 7);
  }
  if (tid < 8) {
    se[tid]  = read_topk_id(topk_ids, m * 8 + tid, ids_is_i64);
    stw[tid] = read_topk_w(topk_w, m * 8 + tid, tw_is_bf16);
  }
  __syncthreads();

  int row = blockIdx.x * 8 + warp; // 0..2047
  int g_sub = lane >> 2;           // 0..7
  const int4* hp = (const int4*)shq;

  // All 8 experts' uint2 loads fit in just 16 registers -> prefetch all 8 at once!
  uint2 pw[8];
  float wgs[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    size_t r_idx = (size_t)se[s] * 2048 + row;
    pw[s]  = w2_u4[r_idx * 32 + lane];
    wgs[s] = __bfloat162float(w2_gs[r_idx * 8 + g_sub]);
  }

  float acc = 0.0f;
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    int4 hv = hp[s * 32 + lane];
    float prod = (float)dp4a_w4a8_16(pw[s], hv) * (wgs[s] * shs[s * 8 + g_sub]);
    float sum = warp_sum_float(prod);
    if (lane == 0) acc += sum * stw[s];
  }
  if (lane == 0) out[(size_t)m * 2048 + row] = __float2bfloat16(acc);
}

// Fast 1-layer Scratch Unpacker for Prefill (M > 32)
__global__ void k_unpack_w4g64_to_i8row(
    const uint2* __restrict__ w_u4,
    const __nv_bfloat16* __restrict__ gscale,
    const __nv_bfloat16* __restrict__ row_scale,
    int8_t* __restrict__ w_i8,
    size_t total_rows, int K) {
  int nvec = K >> 4;
  size_t total_vec = total_rows * (size_t)nvec;
  size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_vec) return;
  size_t row = idx / (size_t)nvec;
  int v = (int)(idx % (size_t)nvec);
  float gs = __bfloat162float(gscale[row * (size_t)(K >> 6) + (v >> 2)]);
  float rs = fmaxf(__bfloat162float(row_scale[row]), 1e-8f);
  float mult = gs / rs;
  uint2 pw = w_u4[idx];
  alignas(16) int8_t out16[16];
  #pragma unroll
  for (int b = 0; b < 4; ++b) {
    int s_lo1 = (int)((pw.x >> (b * 8)) & 0x0fu) - 8;
    int s_hi1 = (int)((pw.x >> (b * 8 + 4)) & 0x0fu) - 8;
    int s_lo2 = (int)((pw.y >> (b * 8)) & 0x0fu) - 8;
    int s_hi2 = (int)((pw.y >> (b * 8 + 4)) & 0x0fu) - 8;
    out16[b]      = (int8_t)max(-127, min(127, __float2int_rn((float)s_lo1 * mult)));
    out16[b + 4]  = (int8_t)max(-127, min(127, __float2int_rn((float)s_hi1 * mult)));
    out16[b + 8]  = (int8_t)max(-127, min(127, __float2int_rn((float)s_lo2 * mult)));
    out16[b + 12] = (int8_t)max(-127, min(127, __float2int_rn((float)s_hi2 * mult)));
  }
  ((int4*)w_i8)[idx] = *(const int4*)out16;
}

// ============================================================================
// 4. Fused 1-Barrier Prologue Group-64 INT8 Dense GEMV/GEMM (1 <= M <= 4, K <= 4096)
//    Eliminates 225 separate k_quant_bf16_g64 kernel launches per step!
// ============================================================================
template <int M_FIXED>
__global__ __launch_bounds__(256, 4) void k_dense_dp4a_g64_fused_smem(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const float* __restrict__ ws_f32,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int N, int K) { // K <= 4096, K % 64 == 0
  __shared__ alignas(16) int8_t sx[M_FIXED * 4096];
  __shared__ float sxs[M_FIXED * 64];

  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int ngroups = K >> 6;
  for (int m = 0; m < M_FIXED; ++m) {
    for (int col0 = tid * 8; col0 < K; col0 += 2048) {
      quant8_g64_in_warp(
          x + (size_t)m * K + col0,
          sx + m * K + col0,
          &sxs[m * ngroups + (col0 >> 6)],
          tid & 7);
    }
  }
  __syncthreads();

  int row = blockIdx.x * 8 + warp;
  if (row >= N) return;

  int nvec = K >> 4;
  const int4* wp = (const int4*)(w + (size_t)row * K);
  float acc[M_FIXED];
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

  for (int v = lane; v < nvec; v += 32) {
    int4 wv = wp[v];
    int g = v >> 2;
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      int4 xv = ((const int4*)(sx + m * K))[v];
      int dp = 0;
      dp = __dp4a(wv.x, xv.x, dp); dp = __dp4a(wv.y, xv.y, dp);
      dp = __dp4a(wv.z, xv.z, dp); dp = __dp4a(wv.w, xv.w, dp);
      acc[m] = fmaf((float)dp, sxs[m * ngroups + g], acc[m]);
    }
  }
  float wsc = ws_f32[row];
  float bval = bias ? __bfloat162float(bias[row]) : 0.0f;
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) {
    float sum = warp_sum_float(acc[m]);
    if (lane == 0) out[(size_t)m * N + row] = __float2bfloat16(sum * wsc + bval);
  }
}

// Fallback for M in 5..8 or K > 4096
__global__ __launch_bounds__(256, 4) void k_dense_dp4a_g64_gmem(
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const int8_t* __restrict__ w, const float* __restrict__ ws_f32,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int row = blockIdx.x * 8 + warp;
  if (row >= N) return;
  int nvec = K >> 4, ngroups = K >> 6;
  const int4* wp = (const int4*)(w + (size_t)row * K);
  const int4* xp = (const int4*)xq;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int v = lane; v < nvec; v += 32) {
    int4 wv = wp[v]; int g = v >> 2;
    for (int m = 0; m < M; ++m) {
      int4 xv = __ldg(&xp[(size_t)m * nvec + v]);
      int dp = 0;
      dp = __dp4a(wv.x, xv.x, dp); dp = __dp4a(wv.y, xv.y, dp);
      dp = __dp4a(wv.z, xv.z, dp); dp = __dp4a(wv.w, xv.w, dp);
      acc[m] = fmaf((float)dp, __ldg(&xs[(size_t)m * ngroups + g]), acc[m]);
    }
  }
  float wsc = ws_f32[row], bval = bias ? __bfloat162float(bias[row]) : 0.0f;
  for (int m = 0; m < M; ++m) {
    float sum = warp_sum_float(acc[m]);
    if (lane == 0) out[(size_t)m * N + row] = __float2bfloat16(sum * wsc + bval);
  }
}

extern "C" {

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

// 2-kernel ONLY for M <= 8 (zero separate k_quant launches!); 3-kernel for 9 <= M <= 32 (C16!)
int moe_w4a8_g64_smallm_forward(
    const void* x, const void* w13_u4, const void* w13_gs_bf16,
    const void* w2_u4, const void* w2_gs_bf16,
    const void* topk_ids, const void* topk_w,
    int8_t* xq_scratch, float* xs_scratch, void* h_bf16, void* out,
    int M, int ids_is_i64, int tw_is_bf16, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  if (M <= 8) {
    k_moe_w4a8_gate_up_fused<<<dim3(64, M * 8), 256, 0, st>>>(
        (const __nv_bfloat16*)x, (const uint2*)w13_u4, (const __nv_bfloat16*)w13_gs_bf16,
        topk_ids, (__nv_bfloat16*)h_bf16, M, ids_is_i64);
  } else {
    k_quant_bf16_g64<<<dim3(1, M), 256, 0, st>>>((const __nv_bfloat16*)x, xq_scratch, xs_scratch, 2048);
    k_moe_w4a8_gate_up_gmem<<<dim3(64, M * 8), 256, 0, st>>>(
        xq_scratch, xs_scratch, (const uint2*)w13_u4, (const __nv_bfloat16*)w13_gs_bf16,
        topk_ids, (__nv_bfloat16*)h_bf16, ids_is_i64);
  }
  k_moe_w4a8_down_fused<<<dim3(256, M), 256, 0, st>>>(
      (const __nv_bfloat16*)h_bf16, (const uint2*)w2_u4, (const __nv_bfloat16*)w2_gs_bf16,
      topk_ids, topk_w, (__nv_bfloat16*)out, ids_is_i64, tw_is_bf16);
  return (int)cudaGetLastError();
}

int unpack_w4g64_to_i8row_forward(
    const void* w_u4, const void* gscale_bf16, const void* row_scale_bf16,
    int8_t* w_i8_out, int64_t total_rows, int K, void* stream_) {
  size_t total_vec = (size_t)total_rows * (size_t)(K >> 4);
  int blocks = (int)((total_vec + 255) / 256);
  k_unpack_w4g64_to_i8row<<<blocks, 256, 0, (cudaStream_t)stream_>>>(
      (const uint2*)w_u4, (const __nv_bfloat16*)gscale_bf16,
      (const __nv_bfloat16*)row_scale_bf16, w_i8_out, (size_t)total_rows, K);
  return (int)cudaGetLastError();
}

// 1-kernel ONLY for M <= 4 & K <= 4096 (eliminates 225 k_quant launches/step!)
int dense_dp4a_g64_fused_forward(
    const void* x, const int8_t* w, const float* ws_f32, const void* bias_bf16,
    int8_t* xq_scratch, float* xs_scratch, void* out,
    int M, int N, int K, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  int blocks = (N + 7) / 8;
  const __nv_bfloat16* bx = (const __nv_bfloat16*)x;
  const __nv_bfloat16* bb = (const __nv_bfloat16*)bias_bf16;
  __nv_bfloat16* bo = (__nv_bfloat16*)out;
  if (K <= 4096 && M <= 4) {
    if (M == 1)      k_dense_dp4a_g64_fused_smem<1><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, bo, N, K);
    else if (M == 2) k_dense_dp4a_g64_fused_smem<2><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, bo, N, K);
    else if (M == 3) k_dense_dp4a_g64_fused_smem<3><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, bo, N, K);
    else             k_dense_dp4a_g64_fused_smem<4><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, bo, N, K);
  } else {
    int qblocks = (K + 2047) / 2048;
    k_quant_bf16_g64<<<dim3(qblocks, M), 256, 0, st>>>(bx, xq_scratch, xs_scratch, K);
    k_dense_dp4a_g64_gmem<<<blocks, 256, 0, st>>>(xq_scratch, xs_scratch, w, ws_f32, bb, bo, M, N, K);
  }
  return (int)cudaGetLastError();
}

} // extern "C"
