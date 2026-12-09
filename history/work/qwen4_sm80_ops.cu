// /opt/sglang_a100/qwen4_sm80_ops.cu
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

DEV float warp_max_float(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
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

template <>
DEV float load_logit_as_f32<float>(const float* p, size_t idx) { return p[idx]; }

template <>
DEV float load_logit_as_f32<__nv_bfloat16>(const __nv_bfloat16* p, size_t idx) {
  return __bfloat162float(p[idx]);
}

template <typename LogitT>
__global__ void k_qsa_det_topk(
    const LogitT* __restrict__ logits,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ lengths,
    int32_t* __restrict__ out,
    int rows, int stride, int topk, int desc_order) {
  int r = blockIdx.x;
  if (r >= rows) return;
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;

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
    for (int i = tid; i < topk; i += 256) {
      out_row[i] = (i < len) ? (desc_order ? (len - 1 - i) : i) : -1;
    }
    return;
  }

  __shared__ int hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem;
  __shared__ int s_out_pos;
  __shared__ int s_eq_used;
  __shared__ int warp_eq[8];
  __shared__ int warp_take[8];

  uint32_t prefix = 0u, mask = 0u;
  int rem = topk;
  size_t row_base = (size_t)r * stride + (size_t)start;

  for (int pass = 0; pass < 4; ++pass) {
    int shift = 24 - pass * 8;
    hist[tid] = 0;
    __syncthreads();

    for (int j = tid; j < len; j += 256) {
      uint32_t k = float_to_ord_u32(load_logit_as_f32<LogitT>(logits, row_base + j));
      if ((k & mask) == prefix) {
        atomicAdd(&hist[(k >> shift) & 255u], 1);
      }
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
    prefix = s_prefix;
    rem = s_rem;
    mask |= (255u << shift);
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
    int eq_rank = s_eq_used + eq_warp_pre + eq_lane_pre;
    bool take = is_gt || (is_eq && (eq_rank < need_eq));

    uint32_t take_mask = __ballot_sync(0xffffffffu, take);
    int take_lane_pre = __popc(take_mask & ((1u << lane) - 1u));
    if (lane == 0) warp_take[warp] = __popc(take_mask);
    __syncthreads();

    int take_warp_pre = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) { if (w < warp) take_warp_pre += warp_take[w]; }
    if (take) {
      int pos_out = s_out_pos + take_warp_pre + take_lane_pre;
      if (pos_out < topk) {
        out_row[desc_order ? (topk - 1 - pos_out) : pos_out] = j;
      }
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

__global__ void k_moe_gate_up_m1(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w13,
    const __nv_bfloat16* __restrict__ w13s,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ h) {
  __shared__ int8_t sx[2048];
  __shared__ float smax[8];
  __shared__ float s_inv_scale;
  __shared__ float s_scale;
  __shared__ int s_exp;

  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;
  if (tid == 0) s_exp = topk_ids[blockIdx.y];

  float mx = 0.0f;
#pragma unroll
  for (int i = tid; i < 2048; i += 256) {
    mx = fmaxf(mx, fabsf(__bfloat162float(x[i])));
  }
  mx = warp_max_float(mx);
  if (lane == 0) smax[warp] = mx;
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? smax[lane] : 0.0f;
    v = warp_max_float(v);
    if (lane == 0) {
      float sc = fmaxf(v / 127.0f, 1e-6f);
      s_scale = sc;
      s_inv_scale = 1.0f / sc;
    }
  }
  __syncthreads();

  float inv = s_inv_scale;
#pragma unroll
  for (int i = tid; i < 2048; i += 256) {
    int q = __float2int_rn(__bfloat162float(x[i]) * inv);
    sx[i] = (int8_t)max(-127, min(127, q));
  }
  __syncthreads();

  int e = s_exp;
  int row_g = blockIdx.x * 8 + warp;
  const int4* xp = (const int4*)sx;
  const int4* wgp = (const int4*)(w13 + ((size_t)e * 1024 + row_g) * 2048);
  const int4* wup = (const int4*)(w13 + ((size_t)e * 1024 + 512 + row_g) * 2048);

  int4 xv0 = xp[lane],      xv1 = xp[lane + 32],  xv2 = xp[lane + 64],  xv3 = xp[lane + 96];
  int4 wg0 = wgp[lane],     wg1 = wgp[lane + 32], wg2 = wgp[lane + 64], wg3 = wgp[lane + 96];
  int4 wu0 = wup[lane],     wu1 = wup[lane + 32], wu2 = wup[lane + 64], wu3 = wup[lane + 96];

  int acc_g = 0, acc_u = 0;
  acc_g = __dp4a(wg0.x, xv0.x, acc_g); acc_g = __dp4a(wg0.y, xv0.y, acc_g);
  acc_g = __dp4a(wg0.z, xv0.z, acc_g); acc_g = __dp4a(wg0.w, xv0.w, acc_g);
  acc_u = __dp4a(wu0.x, xv0.x, acc_u); acc_u = __dp4a(wu0.y, xv0.y, acc_u);
  acc_u = __dp4a(wu0.z, xv0.z, acc_u); acc_u = __dp4a(wu0.w, xv0.w, acc_u);

  acc_g = __dp4a(wg1.x, xv1.x, acc_g); acc_g = __dp4a(wg1.y, xv1.y, acc_g);
  acc_g = __dp4a(wg1.z, xv1.z, acc_g); acc_g = __dp4a(wg1.w, xv1.w, acc_g);
  acc_u = __dp4a(wu1.x, xv1.x, acc_u); acc_u = __dp4a(wu1.y, xv1.y, acc_u);
  acc_u = __dp4a(wu1.z, xv1.z, acc_u); acc_u = __dp4a(wu1.w, xv1.w, acc_u);

  acc_g = __dp4a(wg2.x, xv2.x, acc_g); acc_g = __dp4a(wg2.y, xv2.y, acc_g);
  acc_g = __dp4a(wg2.z, xv2.z, acc_g); acc_g = __dp4a(wg2.w, xv2.w, acc_g);
  acc_u = __dp4a(wu2.x, xv2.x, acc_u); acc_u = __dp4a(wu2.y, xv2.y, acc_u);
  acc_u = __dp4a(wu2.z, xv2.z, acc_u); acc_u = __dp4a(wu2.w, xv2.w, acc_u);

  acc_g = __dp4a(wg3.x, xv3.x, acc_g); acc_g = __dp4a(wg3.y, xv3.y, acc_g);
  acc_g = __dp4a(wg3.z, xv3.z, acc_g); acc_g = __dp4a(wg3.w, xv3.w, acc_g);
  acc_u = __dp4a(wu3.x, xv3.x, acc_u); acc_u = __dp4a(wu3.y, xv3.y, acc_u);
  acc_u = __dp4a(wu3.z, xv3.z, acc_u); acc_u = __dp4a(wu3.w, xv3.w, acc_u);

  acc_g = warp_sum_int(acc_g);
  acc_u = warp_sum_int(acc_u);
  if (lane == 0) {
    float xs = s_scale;
    float g = (float)acc_g * __bfloat162float(w13s[(size_t)e * 1024 + row_g]) * xs;
    float u = (float)acc_u * __bfloat162float(w13s[(size_t)e * 1024 + 512 + row_g]) * xs;
    float silu_g = g / (1.0f + expf(-g));
    h[blockIdx.y * 512 + row_g] = __float2bfloat16(silu_g * u);
  }
}

__global__ void k_quant_h_m1(
    const __nv_bfloat16* __restrict__ h,
    int8_t* __restrict__ hq,
    float* __restrict__ hs) {
  int s = blockIdx.x;
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;
  const __nv_bfloat16* hr = h + s * 512;
  int8_t* qr = hq + s * 512;

  float v0 = __bfloat162float(hr[tid]);
  float v1 = __bfloat162float(hr[tid + 128]);
  float v2 = __bfloat162float(hr[tid + 256]);
  float v3 = __bfloat162float(hr[tid + 384]);
  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  mx = warp_max_float(mx);

  __shared__ float smax[4];
  __shared__ float s_inv;
  if (lane == 0) smax[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 4) ? smax[lane] : 0.0f;
    v = warp_max_float(v);
    if (lane == 0) {
      float sc = fmaxf(v / 127.0f, 1e-6f);
      hs[s] = sc;
      s_inv = 1.0f / sc;
    }
  }
  __syncthreads();
  float inv = s_inv;
  qr[tid]       = (int8_t)max(-127, min(127, __float2int_rn(v0 * inv)));
  qr[tid + 128] = (int8_t)max(-127, min(127, __float2int_rn(v1 * inv)));
  qr[tid + 256] = (int8_t)max(-127, min(127, __float2int_rn(v2 * inv)));
  qr[tid + 384] = (int8_t)max(-127, min(127, __float2int_rn(v3 * inv)));
}

__global__ void k_moe_down_m1(
    const int8_t* __restrict__ hq,
    const float* __restrict__ hs,
    const int8_t* __restrict__ w2,
    const __nv_bfloat16* __restrict__ w2s,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ out) {
  __shared__ int4 shq[8 * 32];
  __shared__ float shs[8];
  __shared__ float stw[8];
  __shared__ int se[8];

  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;

  shq[tid] = ((const int4*)hq)[tid];
  if (tid < 8) {
    shs[tid] = hs[tid];
    stw[tid] = topk_w[tid];
    se[tid]  = topk_ids[tid];
  }
  __syncthreads();

  int row = blockIdx.x * 8 + warp;
  int4 wv[8];
  float wsc[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    size_t r_idx = (size_t)se[s] * 2048 + row;
    wv[s] = ((const int4*)(w2 + r_idx * 512))[lane];
    if (lane == 0) wsc[s] = __bfloat162float(w2s[r_idx]);
  }

  float acc = 0.0f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    int4 hv = shq[s * 32 + lane];
    int a = 0;
    a = __dp4a(wv[s].x, hv.x, a);
    a = __dp4a(wv[s].y, hv.y, a);
    a = __dp4a(wv[s].z, hv.z, a);
    a = __dp4a(wv[s].w, hv.w, a);
    a = warp_sum_int(a);
    if (lane == 0) {
      acc += (float)a * wsc[s] * shs[s] * stw[s];
    }
  }
  if (lane == 0) out[row] = __float2bfloat16(acc);
}

__global__ void k_dense_dp4a_m1(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ ws,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
  extern __shared__ char smem_d[];
  int8_t* sx = (int8_t*)smem_d;
  __shared__ float smax[8];
  __shared__ float s_scale;
  __shared__ float s_inv;

  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;

  float mx = 0.0f;
  for (int i = tid; i < K; i += 256) mx = fmaxf(mx, fabsf(__bfloat162float(x[i])));
  mx = warp_max_float(mx);
  if (lane == 0) smax[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? smax[lane] : 0.0f;
    v = warp_max_float(v);
    if (lane == 0) {
      float sc = fmaxf(v / 127.0f, 1e-6f);
      s_scale = sc;
      s_inv = 1.0f / sc;
    }
  }
  __syncthreads();

  float inv = s_inv;
  for (int i = tid; i < K; i += 256) {
    sx[i] = (int8_t)max(-127, min(127, __float2int_rn(__bfloat162float(x[i]) * inv)));
  }
  __syncthreads();

  int row = blockIdx.x * 8 + warp;
  if (row >= N) return;

  const int4* wp = (const int4*)(w + (size_t)row * K);
  const int4* xp = (const int4*)sx;
  int nvec = K >> 4;
  int acc = 0;
  for (int v = lane; v < nvec; v += 32) {
    int4 wv = wp[v];
    int4 xv = xp[v];
    acc = __dp4a(wv.x, xv.x, acc);
    acc = __dp4a(wv.y, xv.y, acc);
    acc = __dp4a(wv.z, xv.z, acc);
    acc = __dp4a(wv.w, xv.w, acc);
  }
  acc = warp_sum_int(acc);
  if (lane == 0) {
    out[row] = __float2bfloat16((float)acc * __bfloat162float(ws[row]) * s_scale);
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

int moe_dp4a_m1_forward(const void* x, const int8_t* w13, const void* w13s,
                        const int8_t* w2, const void* w2s,
                        const int32_t* topk_ids, const float* topk_w,
                        void* h_bf16, int8_t* h_q, float* h_s, void* out, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  k_moe_gate_up_m1<<<dim3(64, 8), 256, 0, st>>>(
      (const __nv_bfloat16*)x, w13, (const __nv_bfloat16*)w13s, topk_ids, (__nv_bfloat16*)h_bf16);
  k_quant_h_m1<<<8, 128, 0, st>>>((const __nv_bfloat16*)h_bf16, h_q, h_s);
  k_moe_down_m1<<<256, 256, 0, st>>>(
      h_q, h_s, w2, (const __nv_bfloat16*)w2s, topk_ids, topk_w, (__nv_bfloat16*)out);
  return (int)cudaGetLastError();
}

int dense_dp4a_m1_forward(const void* x, const int8_t* w, const void* ws,
                          void* out, int N, int K, void* stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  int blocks = (N + 7) / 8;
  k_dense_dp4a_m1<<<blocks, 256, K, st>>>(
      (const __nv_bfloat16*)x, w, (const __nv_bfloat16*)ws, (__nv_bfloat16*)out, N, K);
  return (int)cudaGetLastError();
}

}  // extern "C"
