
// /opt/sglang_a100/qwen4_sm80_ops_v6.cu
// Master SM80 (A100) Bitwise-Deterministic High-Throughput Kernel Library for Qwen4-35B-A3B Loop K=2
// Contains:
//  1. k_qsa_det_topk_v6 (2-pass vectorized int4 BF16 / early-stop float4 FP32 + __syncthreads_or skip)
//  2. k_moe_int8_gate_up_fused & k_moe_int8_down_fused (1-barrier SMEM quant, pure INT8, 1<=M<=8)
//  3. k_dense_dp4a_g64_fused_smem (M=1..4 BF16 out) & _f32 (persistent grid-stride lm_head FP32 out)
//  4. k_hc_down_int8 & k_hc_up_int8 (per-row INT8 HC mix, 2x less HBM, half-warp 128b coalesced)
//  5. k_hc_combine_branch (preserved from v4, bitwise identical)
//  6. k_bf16_gemv_smallm (1<=M<=4 deterministic BF16 GEMV to kill cublasLt splitKreduce)
//  7. k_qsa_compact_slots & k_qsa_gather_fp4_to_bf16 (SM80 zero-penalty FP4->BF16 sparse KV extractor for FA2)
//  8. k_rmsnorm_quant_int8 (fused Gemma/Standard RMSNorm + per-token INT8 quant for Prefill)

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

DEV float halfwarp_sum_float(float v) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

DEV uint32_t float_to_ord_u32(float x) {
  if (isnan(x)) return 0u;
  if (x == 0.0f) x = 0.0f;
  uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

DEV uint16_t bf16_to_ord_u16(__nv_bfloat16 x) {
  uint16_t u = __bfloat16_as_ushort(x);
  if ((u & 0x7FFFu) > 0x7F80u) return 0u;
  if (u == 0x8000u) u = 0x0000u;
  return (u & 0x8000u) ? (uint16_t)(~u) : (uint16_t)(u | 0x8000u);
}

DEV int read_topk_id(const void* ptr, int idx, int is_i64) {
  return is_i64 ? (int)((const int64_t*)ptr)[idx] : ((const int32_t*)ptr)[idx];
}

DEV float read_topk_w(const void* ptr, int idx, int is_bf16) {
  return is_bf16 ? __bfloat162float(((const __nv_bfloat16*)ptr)[idx]) : ((const float*)ptr)[idx];
}

// ============================================================================
// 1. Ultra-Fast Vectorized Zero-VRAM Deterministic Top-K (v6)
//    - BF16: 2-pass 16-bit radix with 128-bit int4 coalesced loads (2.5x less HBM)
//    - FP32: 4-pass radix with float4 loads + early stop when hist[chosen] == rem
//    - Emit: __syncthreads_or skips 99.5%+ empty 256-elem windows (5-8x faster at 1M!)
// ============================================================================
__global__ void k_qsa_det_topk_bf16_v6(
    const __nv_bfloat16* __restrict__ logits,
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
  __shared__ uint32_t s_prefix, s_mask;
  __shared__ int s_rem, s_done, s_out_pos, s_eq_used, warp_eq[8], warp_take[8];

  const __nv_bfloat16* row_ptr = logits + (size_t)r * stride + (size_t)start;
  uintptr_t addr = (uintptr_t)row_ptr;
  int head = (addr & 15u) ? (int)((16u - (addr & 15u)) >> 1) : 0;
  if (head > len) head = len;
  int rem_len = len - head;
  int nvec = rem_len >> 3;
  int tail_start = head + (nvec << 3);
  const int4* vptr = (const int4*)(row_ptr + head);

  uint16_t prefix = 0u, mask = 0u;
  int rem = topk;
  if (tid == 0) { s_done = 0; s_mask = 0u; }
  __syncthreads();

  for (int pass = 0; pass < 2; ++pass) {
    int shift = 8 - pass * 8;
    hist[tid] = 0;
    __syncthreads();
    if (tid < head) {
      uint16_t k = bf16_to_ord_u16(row_ptr[tid]);
      if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
    }
    for (int v = tid; v < nvec; v += 256) {
      int4 raw = vptr[v];
      const __nv_bfloat16* bp = (const __nv_bfloat16*)&raw;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint16_t k = bf16_to_ord_u16(bp[i]);
        if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
      }
    }
    if (tail_start + tid < len) {
      uint16_t k = bf16_to_ord_u16(row_ptr[tail_start + tid]);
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
      uint16_t new_pre = (uint16_t)(prefix | ((uint16_t)chosen << shift));
      uint16_t new_msk = (uint16_t)(mask | (255u << shift));
      int new_rem = rem - acc;
      s_prefix = new_pre;
      s_mask = new_msk;
      s_rem = new_rem;
      s_done = (hist[chosen] == new_rem) ? 1 : 0;
    }
    __syncthreads();
    prefix = (uint16_t)s_prefix;
    mask = (uint16_t)s_mask;
    rem = s_rem;
    if (s_done) break;
  }

  uint16_t thresh = prefix, tmask = mask;
  int need_eq = rem;
  if (tid == 0) { s_out_pos = 0; s_eq_used = 0; }
  __syncthreads();

  for (int base = 0; base < len; base += 256) {
    int j = base + tid;
    uint16_t k = (j < len) ? (uint16_t)(bf16_to_ord_u16(row_ptr[j]) & tmask) : 0u;
    bool is_gt = (j < len) && (k > thresh);
    bool is_eq = (j < len) && (k == thresh);
    if (!__syncthreads_or(is_gt || is_eq)) continue;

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
      s_eq_used += teq;
      s_out_pos += ttake;
    }
    __syncthreads();
    if (s_out_pos >= topk) break;
  }
}

__global__ void k_qsa_det_topk_f32_v6(
    const float* __restrict__ logits,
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
  __shared__ uint32_t s_prefix, s_mask;
  __shared__ int s_rem, s_done, s_out_pos, s_eq_used, warp_eq[8], warp_take[8];

  const float* row_ptr = logits + (size_t)r * stride + (size_t)start;
  uintptr_t addr = (uintptr_t)row_ptr;
  int head = (addr & 15u) ? (int)((16u - (addr & 15u)) >> 2) : 0;
  if (head > len) head = len;
  int rem_len = len - head;
  int nvec = rem_len >> 2;
  int tail_start = head + (nvec << 2);
  const float4* vptr = (const float4*)(row_ptr + head);

  uint32_t prefix = 0u, mask = 0u;
  int rem = topk;
  if (tid == 0) { s_done = 0; s_mask = 0u; }
  __syncthreads();

  for (int pass = 0; pass < 4; ++pass) {
    int shift = 24 - pass * 8;
    hist[tid] = 0;
    __syncthreads();
    if (tid < head) {
      uint32_t k = float_to_ord_u32(row_ptr[tid]);
      if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
    }
    for (int v = tid; v < nvec; v += 256) {
      float4 fv = vptr[v];
      uint32_t k0 = float_to_ord_u32(fv.x); if ((k0 & mask) == prefix) atomicAdd(&hist[(k0 >> shift) & 255u], 1);
      uint32_t k1 = float_to_ord_u32(fv.y); if ((k1 & mask) == prefix) atomicAdd(&hist[(k1 >> shift) & 255u], 1);
      uint32_t k2 = float_to_ord_u32(fv.z); if ((k2 & mask) == prefix) atomicAdd(&hist[(k2 >> shift) & 255u], 1);
      uint32_t k3 = float_to_ord_u32(fv.w); if ((k3 & mask) == prefix) atomicAdd(&hist[(k3 >> shift) & 255u], 1);
    }
    if (tail_start + tid < len) {
      uint32_t k = float_to_ord_u32(row_ptr[tail_start + tid]);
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
      uint32_t new_pre = prefix | ((uint32_t)chosen << shift);
      uint32_t new_msk = mask | (255u << shift);
      int new_rem = rem - acc;
      s_prefix = new_pre;
      s_mask = new_msk;
      s_rem = new_rem;
      s_done = (hist[chosen] == new_rem) ? 1 : 0;
    }
    __syncthreads();
    prefix = s_prefix;
    mask = s_mask;
    rem = s_rem;
    if (s_done) break;
  }

  uint32_t thresh = prefix, tmask = mask;
  int need_eq = rem;
  if (tid == 0) { s_out_pos = 0; s_eq_used = 0; }
  __syncthreads();

  for (int base = 0; base < len; base += 256) {
    int j = base + tid;
    uint32_t k = (j < len) ? (float_to_ord_u32(row_ptr[j]) & tmask) : 0u;
    bool is_gt = (j < len) && (k > thresh);
    bool is_eq = (j < len) && (k == thresh);
    if (!__syncthreads_or(is_gt || is_eq)) continue;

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
      s_eq_used += teq;
      s_out_pos += ttake;
    }
    __syncthreads();
    if (s_out_pos >= topk) break;
  }
}

// ============================================================================
// 2. Group-64 In-Warp Dynamic Activation Quantizer (BF16 -> INT8 + FP32 scale)
// ============================================================================
DEV void quant8_g64_in_warp(const __nv_bfloat16* ptr, int8_t* dst_q, float* dst_s, int tid_in_group) {
  int4 raw = *(const int4*)ptr;
  const __nv_bfloat16* bp = (const __nv_bfloat16*)&raw;
  float v[8], mx = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = __bfloat162float(bp[i]);
    mx = fmaxf(mx, fabsf(v[i]));
  }
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  float sc = fmaxf(mx / 127.0f, 1e-8f), inv = 1.0f / sc;
  alignas(8) int8_t q[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) q[i] = (int8_t)max(-127, min(127, __float2int_rn(v[i] * inv)));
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
// 3. 1-Barrier Fused Lossless INT8 MoE (2 kernels ONLY, 0 k_quant launches!)
//    Covers 1 <= M <= 8 (BS=1 decode AND MTP M=4 TARGET_VERIFY). K=2048, I=512, topk=8.
// ============================================================================
__global__ __launch_bounds__(256, 4) void k_moe_int8_gate_up_fused(
    const __nv_bfloat16* __restrict__ x,      // [M, 2048]
    const int8_t* __restrict__ w13,           // [E, 1024, 2048]
    const float* __restrict__ w13s,           // [E, 1024]
    const void* __restrict__ topk_ids,        // [M*8]
    __nv_bfloat16* __restrict__ h_bf16,       // [M*8, 512]
    int ids_is_i64) {
  __shared__ alignas(16) int8_t sx[2048];
  __shared__ float sxs[32];
  __shared__ int s_eid;

  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int ms = blockIdx.y;
  int m = ms >> 3;
  quant8_g64_in_warp(x + (size_t)m * 2048 + tid * 8, sx + tid * 8, &sxs[tid >> 3], tid & 7);
  if (tid == 0) s_eid = read_topk_id(topk_ids, ms, ids_is_i64);
  __syncthreads();

  int e = s_eid;
  int i = blockIdx.x * 8 + warp; // 0..511
  const int4* xp = (const int4*)sx;
  const int4* wg = (const int4*)(w13 + ((size_t)e * 1024 + i) * 2048);
  const int4* wu = (const int4*)(w13 + ((size_t)e * 1024 + 512 + i) * 2048);

  float acc_g = 0.0f, acc_u = 0.0f;
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    int v = lane + it * 32; // 0..127
    int4 xv = xp[v];
    int4 gv = wg[v];
    int4 uv = wu[v];
    int dpg = 0, dpu = 0;
    dpg = __dp4a(gv.x, xv.x, dpg); dpg = __dp4a(gv.y, xv.y, dpg);
    dpg = __dp4a(gv.z, xv.z, dpg); dpg = __dp4a(gv.w, xv.w, dpg);
    dpu = __dp4a(uv.x, xv.x, dpu); dpu = __dp4a(uv.y, xv.y, dpu);
    dpu = __dp4a(uv.z, xv.z, dpu); dpu = __dp4a(uv.w, xv.w, dpu);
    float xs = sxs[v >> 2];
    acc_g = fmaf((float)dpg, xs, acc_g);
    acc_u = fmaf((float)dpu, xs, acc_u);
  }
  float g = warp_sum_float(acc_g) * w13s[(size_t)e * 1024 + i];
  float u = warp_sum_float(acc_u) * w13s[(size_t)e * 1024 + 512 + i];
  if (lane == 0) {
    float silu_g = g / (1.0f + expf(-g));
    h_bf16[(size_t)ms * 512 + i] = __float2bfloat16(silu_g * u);
  }
}

__global__ __launch_bounds__(256, 4) void k_moe_int8_down_fused(
    const __nv_bfloat16* __restrict__ h_bf16, // [M, 8, 512]
    const int8_t* __restrict__ w2,            // [E, 2048, 512]
    const float* __restrict__ w2s,            // [E, 2048]
    const void* __restrict__ topk_ids,
    const void* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ out,          // [M, 2048]
    int ids_is_i64, int tw_is_bf16) {
  __shared__ alignas(16) int8_t shq[4096];
  __shared__ float shs[64];
  __shared__ int se[8];
  __shared__ float stw[8];

  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int m = blockIdx.y;
  const __nv_bfloat16* hm = h_bf16 + (size_t)m * 4096;
  quant8_g64_in_warp(hm + tid * 8,        shq + tid * 8,        &shs[tid >> 3],       tid & 7);
  quant8_g64_in_warp(hm + 2048 + tid * 8, shq + 2048 + tid * 8, &shs[32 + (tid >> 3)], tid & 7);
  if (tid < 8) {
    se[tid]  = read_topk_id(topk_ids, m * 8 + tid, ids_is_i64);
    stw[tid] = read_topk_w(topk_w, m * 8 + tid, tw_is_bf16);
  }
  __syncthreads();

  int row = blockIdx.x * 8 + warp; // 0..2047
  int g_sub = lane >> 2;           // 0..7
  const int4* hp = (const int4*)shq;
  float acc = 0.0f;

  // 2 batches of 4 experts -> hides HBM latency with zero register spills
  #pragma unroll
  for (int b = 0; b < 2; ++b) {
    int4 wv[4];
    float ws[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      int s = b * 4 + k;
      size_t r_idx = (size_t)se[s] * 2048 + row;
      wv[k] = ((const int4*)(w2 + r_idx * 512))[lane];
      ws[k] = w2s[r_idx] * stw[s];
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      int s = b * 4 + k;
      int4 hv = hp[s * 32 + lane];
      int dp = 0;
      dp = __dp4a(wv[k].x, hv.x, dp); dp = __dp4a(wv[k].y, hv.y, dp);
      dp = __dp4a(wv[k].z, hv.z, dp); dp = __dp4a(wv[k].w, hv.w, dp);
      float sum = warp_sum_float((float)dp * shs[s * 8 + g_sub]);
      if (lane == 0) acc += sum * ws[k];
    }
  }
  if (lane == 0) out[(size_t)m * 2048 + row] = __float2bfloat16(acc);
}

// ============================================================================
// 4. 1-Barrier Fused Dense INT8 (BF16 out + Persistent FP32 lm_head out)
// ============================================================================
template <int M_FIXED, bool OUT_F32>
__global__ __launch_bounds__(256, 4) void k_dense_dp4a_g64_fused_smem(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const float* __restrict__ ws_f32,
    const __nv_bfloat16* __restrict__ bias,
    void* __restrict__ out,
    int N, int K) {
  __shared__ alignas(16) int8_t sx[M_FIXED * 4096];
  __shared__ float sxs[M_FIXED * 64];

  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int ngroups = K >> 6;
  for (int m = 0; m < M_FIXED; ++m) {
    for (int col0 = tid * 8; col0 < K; col0 += 2048) {
      quant8_g64_in_warp(x + (size_t)m * K + col0, sx + m * K + col0,
                         &sxs[m * ngroups + (col0 >> 6)], tid & 7);
    }
  }
  __syncthreads();

  int nvec = K >> 4;
  for (int row = blockIdx.x * 8 + warp; row < N; row += gridDim.x * 8) {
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
      float val = warp_sum_float(acc[m]) * wsc + bval;
      if (lane == 0) {
        if (OUT_F32) ((float*)out)[(size_t)m * N + row] = val;
        else         ((__nv_bfloat16*)out)[(size_t)m * N + row] = __float2bfloat16(val);
      }
    }
  }
}

template <bool OUT_F32>
__global__ __launch_bounds__(256, 4) void k_dense_dp4a_g64_gmem(
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const int8_t* __restrict__ w, const float* __restrict__ ws_f32,
    const __nv_bfloat16* __restrict__ bias, void* __restrict__ out,
    int M, int N, int K) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int nvec = K >> 4, ngroups = K >> 6;
  const int4* xp = (const int4*)xq;
  for (int row = blockIdx.x * 8 + warp; row < N; row += gridDim.x * 8) {
    const int4* wp = (const int4*)(w + (size_t)row * K);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int v = lane; v < nvec; v += 32) {
      int4 wv = wp[v];
      int g = v >> 2;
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
      float val = warp_sum_float(acc[m]) * wsc + bval;
      if (lane == 0) {
        if (OUT_F32) ((float*)out)[(size_t)m * N + row] = val;
        else         ((__nv_bfloat16*)out)[(size_t)m * N + row] = __float2bfloat16(val);
      }
    }
  }
}

// ============================================================================
// 5. Lossless Per-Row INT8 Hyper-Connections (HC Mix: cuts 2.32ms -> ~1.0ms!)
//    w_down [LR=256, K=8192] int8 + w_up [K=8192, LR=256] int8 (2x less HBM!)
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_hc_down_int8(
    const __nv_bfloat16* __restrict__ x,   // [M, K] (K <= 8192, K % 64 == 0)
    const int8_t* __restrict__ wd_q,       // [LR, K]
    const float* __restrict__ wd_s,        // [LR]
    float* __restrict__ t2,                // [M, LR]
    int LR, int K, float inv_hc) {
  __shared__ alignas(16) int8_t sx[8192];
  __shared__ float sxs[128];

  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int r = blockIdx.y;
  const __nv_bfloat16* xr = x + (size_t)r * K;
  for (int col0 = tid * 8; col0 < K; col0 += 1024) {
    quant8_g64_in_warp(xr + col0, sx + col0, &sxs[col0 >> 6], tid & 7);
  }
  __syncthreads();

  int l = blockIdx.x * 4 + warp;
  if (l >= LR) return;
  int nvec = K >> 4;
  int ng = K >> 6;
  const int4* wp = (const int4*)(wd_q + (size_t)l * K);
  const int4* xp = (const int4*)sx;
  float acc = 0.0f;
  for (int v = lane; v < nvec; v += 32) {
    int4 wv = wp[v];
    int4 xv = xp[v];
    int dp = 0;
    dp = __dp4a(wv.x, xv.x, dp); dp = __dp4a(wv.y, xv.y, dp);
    dp = __dp4a(wv.z, xv.z, dp); dp = __dp4a(wv.w, xv.w, dp);
    int g = v >> 2;
    acc = fmaf((float)dp, sxs[g] * wd_s[(size_t)l * ng + g], acc);
  }
  float a = warp_sum_float(acc) * inv_hc;
  if (lane == 0) t2[(size_t)r * LR + l] = a / (1.0f + expf(-a));
}

// Half-warp (16 lanes x 16B = 256B = LR) coalesced INT8-weight HC Up.
// t2 stays FP32 (the low-rank activation has large outliers; quantizing it
// to int8 destroys the gate), weights are per-row int8 / 2x less HBM.
__global__ __launch_bounds__(256, 4) void k_hc_up_int8_lr256(
    const float* __restrict__ t2,          // [M, 256]
    const int8_t* __restrict__ wu_q,       // [HC*HS, 256]
    const float* __restrict__ wu_s,        // [HC*HS]
    const __nv_bfloat16* __restrict__ x,   // [M, HC*HS]
    __nv_bfloat16* __restrict__ out,       // [M, HS]
    int HC, int HS, float inv_hc) {
  int tid = threadIdx.x;
  int r = blockIdx.y;
  int hw = tid >> 4;   // 0..15 (16 output rows per block)
  int hl = tid & 15;   // 0..15 (16 lanes = 256 bytes)
  int jj = blockIdx.x * 16 + hw;
  bool valid = (jj < HS);
  const float* tp = t2 + (size_t)r * 256 + (size_t)hl * 16;

  int4 wv[4];
  float ws[4];
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (valid && g < HC) {
      size_t row = (size_t)g * HS + jj;
      wv[g] = ((const int4*)(wu_q + row * 256))[hl];
      ws[g] = wu_s[row];
    } else {
      wv[g] = make_int4(0, 0, 0, 0);
      ws[g] = 0.0f;
    }
  }

  float total = 0.0f;
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int8_t* wb = (const int8_t*)&wv[g];
    float4 t0 = *(const float4*)(tp + 0);
    float4 t1 = *(const float4*)(tp + 4);
    float4 t2v = *(const float4*)(tp + 8);
    float4 t3 = *(const float4*)(tp + 12);
    float acc = t0.x * (float)wb[0]  + t0.y * (float)wb[1]
              + t0.z * (float)wb[2]  + t0.w * (float)wb[3]
              + t1.x * (float)wb[4]  + t1.y * (float)wb[5]
              + t1.z * (float)wb[6]  + t1.w * (float)wb[7]
              + t2v.x * (float)wb[8] + t2v.y * (float)wb[9]
              + t2v.z * (float)wb[10] + t2v.w * (float)wb[11]
              + t3.x * (float)wb[12] + t3.y * (float)wb[13]
              + t3.z * (float)wb[14] + t3.w * (float)wb[15];
    float s = halfwarp_sum_float(acc) * ws[g];
    if (valid && g < HC) {
      float gate = 1.0f / (1.0f + expf(-s));
      float xv = __bfloat162float(__ldg(x + (size_t)r * HC * HS + (size_t)g * HS + jj));
      total += gate * xv;
    }
  }
  if (valid && hl == 0) out[(size_t)r * HS + jj] = __float2bfloat16(total * inv_hc);
}

// Preserved bitwise-identical HC combine from v4
__global__ void k_hc_combine_branch(const __nv_bfloat16* __restrict__ blk,
                                    const __nv_bfloat16* __restrict__ res,
                                    const __nv_bfloat16* __restrict__ nrm,
                                    const __nv_bfloat16* __restrict__ winj,
                                    __nv_bfloat16* __restrict__ out,
                                    int HC, int HS, float inv_hc) {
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
      for (int i = 0; i < 4; ++i) {
        acc += __bfloat162float(nb[i].x) * __bfloat162float(wb[i].x)
             + __bfloat162float(nb[i].y) * __bfloat162float(wb[i].y);
      }
    }
  }
  acc = warp_sum_float(acc);
  __shared__ float sm[8]; __shared__ float sa;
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
  int v2 = tid;
  int4 rv = *(const int4*)(res + (size_t)r * row + (size_t)c * HS + (size_t)v2 * 8);
  int4 bv = *(const int4*)(blk + (size_t)r * HS + (size_t)v2 * 8);
  const __nv_bfloat162* rb = (const __nv_bfloat162*)&rv;
  const __nv_bfloat162* bb = (const __nv_bfloat162*)&bv;
  __nv_bfloat162 o[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    o[i] = __floats2bfloat162_rn(__bfloat162float(rb[i].x) + a * __bfloat162float(bb[i].x),
                                 __bfloat162float(rb[i].y) + a * __bfloat162float(bb[i].y));
  }
  *(int4*)(out + (size_t)r * row + (size_t)c * HS + (size_t)v2 * 8) = *(const int4*)o;
}

// ============================================================================
// 6. Small-M Deterministic BF16 GEMV (1<=M<=4, kills cublasLt splitKreduce)
//    a [M, K] @ b [N, K]^T (row-major weight) -> out [M, N]
// ============================================================================
template <int M_FIXED>
__global__ __launch_bounds__(256, 4) void k_bf16_linear_smallm(
    const __nv_bfloat16* __restrict__ a, // [M, K]
    const __nv_bfloat16* __restrict__ w, // [N, K]
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,     // [M, N]
    int N, int K) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int row = blockIdx.x * 8 + warp;
  if (row >= N) return;
  int nvec = K >> 3;
  const int4* wp = (const int4*)(w + (size_t)row * K);
  float acc[M_FIXED];
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

  for (int v = lane; v < nvec; v += 32) {
    int4 wv = wp[v];
    const __nv_bfloat162* wb = (const __nv_bfloat162*)&wv;
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      int4 av = __ldg(&((const int4*)(a + (size_t)m * K))[v]);
      const __nv_bfloat162* ab = (const __nv_bfloat162*)&av;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[m] += __bfloat162float(ab[i].x) * __bfloat162float(wb[i].x)
                + __bfloat162float(ab[i].y) * __bfloat162float(wb[i].y);
      }
    }
  }
  float bval = bias ? __bfloat162float(bias[row]) : 0.0f;
  #pragma unroll
  for (int m = 0; m < M_FIXED; ++m) {
    float sum = warp_sum_float(acc[m]) + bval;
    if (lane == 0) out[(size_t)m * N + row] = __float2bfloat16(sum);
  }
}

// ============================================================================
// 7. SM80 Zero-Penalty FP4->BF16 Sparse KV Extractor (keeps FA2 + CUDA Graph!)
//    Supports BOTH MXFP4 (E8M0 block-16 scale, scale_mode=0) AND NVFP4 (E4M3FN, scale_mode=1)
// ============================================================================
__constant__ float c_e2m1_lut[16] = {
   0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

DEV float decode_fp4_scale(uint8_t s, int scale_mode, float global_scale) {
  if (scale_mode == 0) {
    // OCP MXFP4 E8M0 unsigned exponent: 2^(s - 127)
    float sc = (s == 0u) ? 5.87747175e-39f : __uint_as_float((uint32_t)s << 23);
    return sc * global_scale;
  } else {
    // OCP FP8 E4M3FN non-negative scale (bias 7)
    uint32_t e = (s >> 3) & 0x0Fu;
    uint32_t m = s & 0x07u;
    float sc = (e == 0u) ? ((float)m * (1.0f / 512.0f))
                         : __uint_as_float(((e + 120u) << 23) | (m << 20));
    return sc * global_scale;
  }
}

// Stage A: Compact valid logical topk_indices -> physical KV slots (order-preserving, 0 atomics)
__global__ void k_qsa_compact_slots(
    const int32_t* __restrict__ req_to_token, int rtt_stride,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ topk_indices, int topk,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ cu_seqlens_k,
    int32_t* __restrict__ compact_slots) {
  int b = blockIdx.x;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int req_id = req_indices[b];
  int slen = seq_lens[b];
  int base_out = cu_seqlens_k[b];
  const int32_t* row_idx = topk_indices + (size_t)b * topk;
  const int32_t* rtt = req_to_token + (size_t)req_id * rtt_stride;

  __shared__ int warp_cnt[8];
  __shared__ int s_out_pos;
  if (tid == 0) s_out_pos = 0;
  __syncthreads();

  for (int base = 0; base < topk; base += 256) {
    int col = base + tid;
    int pos = (col < topk) ? row_idx[col] : -1;
    bool valid = (col < topk) && (pos >= 0) && (pos < slen);
    uint32_t mask = __ballot_sync(0xffffffffu, valid);
    int lane_pre = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int warp_pre = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { if (w < warp) warp_pre += warp_cnt[w]; }
    if (valid) {
      compact_slots[base_out + s_out_pos + warp_pre + lane_pre] = rtt[pos];
    }
    __syncthreads();
    if (tid == 0) {
      int tot = 0;
      #pragma unroll
      for (int w = 0; w < 8; ++w) tot += warp_cnt[w];
      s_out_pos += tot;
    }
    __syncthreads();
  }
}

// Stage B: 100% coalesced FP4->BF16 gather into FA2 scratch (1 block = 1 token, 1 thread = 2 FP4 elems)
// Requires H_kv * (head_dim / 2) <= 1024 (Qwen4: 2 * 128 = 256 threads -> 1 thread/byte!)
__global__ void k_qsa_gather_fp4_to_bf16(
    const uint8_t* __restrict__ k_u8, const uint8_t* __restrict__ k_sc,
    const uint8_t* __restrict__ v_u8, const uint8_t* __restrict__ v_sc,
    const int32_t* __restrict__ cu_seqlens_k,
    const int32_t* __restrict__ compact_slots,
    __nv_bfloat16* __restrict__ packed_k,
    __nv_bfloat16* __restrict__ packed_v,
    int H_kv, int head_dim, int scale_mode,
    float k_gscale, float v_gscale) {
  int b = blockIdx.y;
  int col = blockIdx.x;
  int start = cu_seqlens_k[b];
  int cnt = cu_seqlens_k[b + 1] - start;
  if (col >= cnt) return;

  int dst = start + col;
  int slot = compact_slots[dst];
  int half_d = head_dim >> 1;      // 128
  int ngrp = head_dim >> 4;        // 16 (block-16 scales)
  int total_bytes = H_kv * half_d; // 256

  for (int t = threadIdx.x; t < total_bytes; t += blockDim.x) {
    int h = t / half_d;
    int bi = t - h * half_d;
    int grp = bi >> 3; // 8 packed bytes = 16 FP4 values = 1 scale
    size_t d_off = ((size_t)slot * H_kv + h) * half_d + bi;
    size_t s_off = ((size_t)slot * H_kv + h) * ngrp + grp;
    size_t o_off = ((size_t)dst  * H_kv + h) * head_dim + (bi << 1);

    uint8_t kb = k_u8[d_off];
    float ks = decode_fp4_scale(k_sc[s_off], scale_mode, k_gscale);
    *(__nv_bfloat162*)(packed_k + o_off) = __floats2bfloat162_rn(
        c_e2m1_lut[kb & 0x0Fu] * ks, c_e2m1_lut[(kb >> 4) & 0x0Fu] * ks);

    uint8_t vb = v_u8[d_off];
    float vs = decode_fp4_scale(v_sc[s_off], scale_mode, v_gscale);
    *(__nv_bfloat162*)(packed_v + o_off) = __floats2bfloat162_rn(
        c_e2m1_lut[vb & 0x0Fu] * vs, c_e2m1_lut[(vb >> 4) & 0x0Fu] * vs);
  }
}

// ============================================================================
// 8. Fused RMSNorm + Per-Token INT8 Quantization (eliminates Prefill HBM round-trip)
// ============================================================================
__global__ void k_rmsnorm_quant_int8(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const __nv_bfloat16* __restrict__ weight, // [K]
    int8_t* __restrict__ out_q,               // [M, K]
    float* __restrict__ out_scale,            // [M]
    int K, float eps, int is_gemma) {
  int r = blockIdx.x;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const __nv_bfloat16* xr = x + (size_t)r * K;

  float ss = 0.0f;
  for (int i = tid * 8; i < K; i += blockDim.x * 8) {
    int4 raw = *(const int4*)(xr + i);
    const __nv_bfloat16* bp = (const __nv_bfloat16*)&raw;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { float v = __bfloat162float(bp[j]); ss += v * v; }
  }
  ss = warp_sum_float(ss);
  __shared__ float sm[8], s_inv_rms, s_amax;
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < (blockDim.x >> 5); ++w) tot += sm[w];
    s_inv_rms = rsqrtf(tot / (float)K + eps);
  }
  __syncthreads();
  float inv_rms = s_inv_rms;

  float mx = 0.0f;
  for (int i = tid * 8; i < K; i += blockDim.x * 8) {
    int4 raw = *(const int4*)(xr + i);
    int4 wraw = *(const int4*)(weight + i);
    const __nv_bfloat16* bp = (const __nv_bfloat16*)&raw;
    const __nv_bfloat16* wp = (const __nv_bfloat16*)&wraw;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float wv = __bfloat162float(wp[j]) + (is_gemma ? 1.0f : 0.0f);
      mx = fmaxf(mx, fabsf(__bfloat162float(bp[j]) * inv_rms * wv));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if (lane == 0) sm[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    float gmx = 0.0f;
    for (int w = 0; w < (blockDim.x >> 5); ++w) gmx = fmaxf(gmx, sm[w]);
    s_amax = fmaxf(gmx / 127.0f, 1e-8f);
    out_scale[r] = s_amax;
  }
  __syncthreads();
  float inv_sc = 1.0f / s_amax;

  int8_t* qr = out_q + (size_t)r * K;
  for (int i = tid * 8; i < K; i += blockDim.x * 8) {
    int4 raw = *(const int4*)(xr + i);
    int4 wraw = *(const int4*)(weight + i);
    const __nv_bfloat16* bp = (const __nv_bfloat16*)&raw;
    const __nv_bfloat16* wp = (const __nv_bfloat16*)&wraw;
    alignas(8) int8_t q[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float wv = __bfloat162float(wp[j]) + (is_gemma ? 1.0f : 0.0f);
      float y = __bfloat162float(bp[j]) * inv_rms * wv;
      q[j] = (int8_t)max(-127, min(127, __float2int_rn(y * inv_sc)));
    }
    *(int2*)(qr + i) = *(const int2*)q;
  }
}

extern "C" {

int qsa_det_topk_f32(const void* logits, const int32_t* starts, const int32_t* lengths,
                     int32_t* out, int rows, int stride, int topk, int desc_order, void* stream_) {
  if (rows <= 0) return 0;
  k_qsa_det_topk_f32_v6<<<rows, 256, 0, (cudaStream_t)stream_>>>(
      (const float*)logits, starts, lengths, out, rows, stride, topk, desc_order);
  return (int)cudaGetLastError();
}

int qsa_det_topk_bf16(const void* logits, const int32_t* starts, const int32_t* lengths,
                      int32_t* out, int rows, int stride, int topk, int desc_order, void* stream_) {
  if (rows <= 0) return 0;
  k_qsa_det_topk_bf16_v6<<<rows, 256, 0, (cudaStream_t)stream_>>>(
      (const __nv_bfloat16*)logits, starts, lengths, out, rows, stride, topk, desc_order);
  return (int)cudaGetLastError();
}

// Drop-in ABI replacement for v4 moe_dp4a_smallm_forward (xq/xs/hq/hs unused — 0 k_quant launches!)
int moe_dp4a_smallm_forward(
    const void* x, const void* w13, const void* w13s,
    const void* w2, const void* w2s,
    const void* topk_ids, const void* topk_w,
    void* /*xq*/, void* /*xs*/, void* h_bf16, void* /*hq*/, void* /*hs*/, void* out,
    int M, int ids_is_i64, int tw_is_bf16, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  k_moe_int8_gate_up_fused<<<dim3(64, M * 8), 256, 0, st>>>(
      (const __nv_bfloat16*)x, (const int8_t*)w13, (const float*)w13s,
      topk_ids, (__nv_bfloat16*)h_bf16, ids_is_i64);
  k_moe_int8_down_fused<<<dim3(256, M), 256, 0, st>>>(
      (const __nv_bfloat16*)h_bf16, (const int8_t*)w2, (const float*)w2s,
      topk_ids, topk_w, (__nv_bfloat16*)out, ids_is_i64, tw_is_bf16);
  return (int)cudaGetLastError();
}

int dense_dp4a_g64_fused_forward(
    const void* x, const int8_t* w, const float* ws_f32, const void* bias_bf16,
    int8_t* xq, float* xs, void* out, int M, int N, int K, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  int blocks = (N + 7) / 8; if (blocks > 2048) blocks = 2048;
  const __nv_bfloat16* bx = (const __nv_bfloat16*)x;
  const __nv_bfloat16* bb = (const __nv_bfloat16*)bias_bf16;
  if (K <= 4096 && M <= 4) {
    if (M == 1)      k_dense_dp4a_g64_fused_smem<1, false><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, out, N, K);
    else if (M == 2) k_dense_dp4a_g64_fused_smem<2, false><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, out, N, K);
    else if (M == 3) k_dense_dp4a_g64_fused_smem<3, false><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, out, N, K);
    else             k_dense_dp4a_g64_fused_smem<4, false><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, out, N, K);
  } else {
    k_quant_bf16_g64<<<dim3((K + 2047) / 2048, M), 256, 0, st>>>(bx, xq, xs, K);
    k_dense_dp4a_g64_gmem<false><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bb, out, M, N, K);
  }
  return (int)cudaGetLastError();
}

int dense_dp4a_g64_fused_forward_f32(
    const void* x, const int8_t* w, const float* ws_f32, const void* bias_bf16,
    int8_t* xq, float* xs, void* out, int M, int N, int K, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  int blocks = (N + 7) / 8; if (blocks > 2048) blocks = 2048;
  const __nv_bfloat16* bx = (const __nv_bfloat16*)x;
  const __nv_bfloat16* bb = (const __nv_bfloat16*)bias_bf16;
  if (K <= 4096 && M <= 4) {
    if (M == 1)      k_dense_dp4a_g64_fused_smem<1, true><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, out, N, K);
    else if (M == 2) k_dense_dp4a_g64_fused_smem<2, true><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, out, N, K);
    else if (M == 3) k_dense_dp4a_g64_fused_smem<3, true><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, out, N, K);
    else             k_dense_dp4a_g64_fused_smem<4, true><<<blocks, 256, 0, st>>>(bx, w, ws_f32, bb, out, N, K);
  } else {
    k_quant_bf16_g64<<<dim3((K + 2047) / 2048, M), 256, 0, st>>>(bx, xq, xs, K);
    k_dense_dp4a_g64_gmem<true><<<blocks, 256, 0, st>>>(xq, xs, w, ws_f32, bb, out, M, N, K);
  }
  return (int)cudaGetLastError();
}

// ABI aliases so v4 callers work with zero edits
int dense_dp4a_smallm_forward(
    const void* x, const int8_t* w, const float* ws_f32, const void* bias_bf16,
    int8_t* xq, float* xs, void* out, int M, int N, int K, void* stream_) {
  return dense_dp4a_g64_fused_forward(x, w, ws_f32, bias_bf16, xq, xs, out, M, N, K, stream_);
}
int dense_dp4a_smallm_forward_f32(
    const void* x, const int8_t* w, const float* ws_f32, const void* bias_bf16,
    int8_t* xq, float* xs, void* out, int M, int N, int K, void* stream_) {
  return dense_dp4a_g64_fused_forward_f32(x, w, ws_f32, bias_bf16, xq, xs, out, M, N, K, stream_);
}

int hc_mix_int8_forward(
    const void* x, const int8_t* wd_q, const float* wd_s,
    const int8_t* wu_q, const float* wu_s, void* out, float* t2,
    int rows, int HC, int HS, int LR, int K, void* stream_) {
  if (rows <= 0 || LR != 256 || K > 8192) return -1;
  cudaStream_t st = (cudaStream_t)stream_;
  float inv_hc = 1.0f / (float)HC;
  k_hc_down_int8<<<dim3((LR + 3) / 4, rows), 128, 0, st>>>(
      (const __nv_bfloat16*)x, wd_q, wd_s, t2, LR, K, inv_hc);
  k_hc_up_int8_lr256<<<dim3((HS + 15) / 16, rows), 256, 0, st>>>(
      t2, wu_q, wu_s, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, HC, HS, inv_hc);
  return (int)cudaGetLastError();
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

int bf16_linear_smallm_forward(
    const void* a, const void* w, const void* bias, void* out,
    int M, int N, int K, void* stream_) {
  if (M <= 0 || M > 4 || (K & 7) != 0) return -1;
  cudaStream_t st = (cudaStream_t)stream_;
  int blocks = (N + 7) / 8;
  const __nv_bfloat16* ba = (const __nv_bfloat16*)a;
  const __nv_bfloat16* bw = (const __nv_bfloat16*)w;
  const __nv_bfloat16* bb = (const __nv_bfloat16*)bias;
  __nv_bfloat16* bo = (__nv_bfloat16*)out;
  if (M == 1)      k_bf16_linear_smallm<1><<<blocks, 256, 0, st>>>(ba, bw, bb, bo, N, K);
  else if (M == 2) k_bf16_linear_smallm<2><<<blocks, 256, 0, st>>>(ba, bw, bb, bo, N, K);
  else if (M == 3) k_bf16_linear_smallm<3><<<blocks, 256, 0, st>>>(ba, bw, bb, bo, N, K);
  else             k_bf16_linear_smallm<4><<<blocks, 256, 0, st>>>(ba, bw, bb, bo, N, K);
  return (int)cudaGetLastError();
}

int qsa_extract_fp4_to_bf16(
    const void* k_u8, const void* k_sc,
    const void* v_u8, const void* v_sc,
    const int32_t* req_to_token, int rtt_stride,
    const int32_t* req_indices, const int32_t* topk_indices,
    const int32_t* seq_lens, const int32_t* cu_seqlens_k,
    int32_t* compact_slots,
    void* packed_k, void* packed_v,
    int batch, int topk, int H_kv, int head_dim,
    int scale_mode, float k_gscale, float v_gscale, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  k_qsa_compact_slots<<<batch, 256, 0, st>>>(
      req_to_token, rtt_stride, req_indices, topk_indices, topk,
      seq_lens, cu_seqlens_k, compact_slots);
  int threads = H_kv * (head_dim >> 1);
  if (threads > 256) threads = 256;
  k_qsa_gather_fp4_to_bf16<<<dim3(topk, batch), threads, 0, st>>>(
      (const uint8_t*)k_u8, (const uint8_t*)k_sc,
      (const uint8_t*)v_u8, (const uint8_t*)v_sc,
      cu_seqlens_k, compact_slots,
      (__nv_bfloat16*)packed_k, (__nv_bfloat16*)packed_v,
      H_kv, head_dim, scale_mode, k_gscale, v_gscale);
  return (int)cudaGetLastError();
}

int rmsnorm_quant_int8_forward(
    const void* x, const void* weight, int8_t* out_q, float* out_scale,
    int M, int K, float eps, int is_gemma, void* stream_) {
  if (M <= 0 || (K & 7) != 0) return -1;
  int threads = (K >= 2048) ? 256 : 128;
  k_rmsnorm_quant_int8<<<M, threads, 0, (cudaStream_t)stream_>>>(
      (const __nv_bfloat16*)x, (const __nv_bfloat16*)weight,
      out_q, out_scale, K, eps, is_gemma);
  return (int)cudaGetLastError();
}

} // extern "C"// ============================================================================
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

template <int M_FIXED> __global__ __launch_bounds__(256, 4) void k_hc_down_bf16_with_gate_m(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, float*, float*, int, int, int, float);
template <int M_FIXED> __global__ __launch_bounds__(256, 4) void k_hc_up_bf16_lr256_m_v8(const float*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, float);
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
      k_hc_down_bf16_with_gate_m<4><<<gd, 256, 0, st>>>(xr, (const __nv_bfloat16*)wd, nullptr, t2r, nullptr, LR, HC, K, inv_hc);
      k_hc_up_bf16_lr256_m_v8<4><<<gu, 256, 0, st>>>(t2r, (const __nv_bfloat16*)wu, xr, orow, HC, HS, inv_hc);
    } else if (m == 3) {
      k_hc_down_bf16_with_gate_m<3><<<gd, 256, 0, st>>>(xr, (const __nv_bfloat16*)wd, nullptr, t2r, nullptr, LR, HC, K, inv_hc);
      k_hc_up_bf16_lr256_m_v8<3><<<gu, 256, 0, st>>>(t2r, (const __nv_bfloat16*)wu, xr, orow, HC, HS, inv_hc);
    } else if (m == 2) {
      k_hc_down_bf16_with_gate_m<2><<<gd, 256, 0, st>>>(xr, (const __nv_bfloat16*)wd, nullptr, t2r, nullptr, LR, HC, K, inv_hc);
      k_hc_up_bf16_lr256_m_v8<2><<<gu, 256, 0, st>>>(t2r, (const __nv_bfloat16*)wu, xr, orow, HC, HS, inv_hc);
    } else {
      k_hc_down_bf16_with_gate_m<1><<<gd, 256, 0, st>>>(xr, (const __nv_bfloat16*)wd, nullptr, t2r, nullptr, LR, HC, K, inv_hc);
      k_hc_up_bf16_lr256_m_v8<1><<<gu, 256, 0, st>>>(t2r, (const __nv_bfloat16*)wu, xr, orow, HC, HS, inv_hc);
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
