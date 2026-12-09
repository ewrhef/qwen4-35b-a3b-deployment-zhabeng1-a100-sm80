"""SM80 __dp4a MoE dual-kernel for Qwen4 K=2 (M<=32).

Kernels:
  1) quant_x:  per-token symmetric int8 quantization of hidden states.
  2) bucket:   group (token, slot) pairs by expert id on device (no host sync).
  3) gate_up:  int8 GEMV gate/up + silu -> h[M,8,512] bf16, one weight read per (expert,row).
  4) down:     int8 GEMV down, fixed e=0..7 accumulation -> out[M,2048] bf16.

All numeric reductions use fixed-order warp shuffles, no atomics on values.
"""

import os
os.environ.setdefault("MAX_JOBS", "2")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")

import torch
from torch.utils.cpp_extension import load_inline

_CUDA = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define DEV __device__ __forceinline__

DEV int warp_reduce(int v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

// ---------------------------------------------------------------- quant_x
__global__ void k_quant_x(const __nv_bfloat16* __restrict__ x, int8_t* __restrict__ xq,
                          float* __restrict__ xs, int M, int K) {
  int t = blockIdx.x;
  if (t >= M) return;
  const __nv_bfloat16* xr = x + (size_t)t * K;
  int8_t* qr = xq + (size_t)t * K;
  float mx = 0.f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    float v = fabsf(__bfloat162float(xr[i]));
    mx = fmaxf(mx, v);
  }
  __shared__ float smax[256];
  smax[threadIdx.x] = mx;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + s]);
    __syncthreads();
  }
  float scale = smax[0] / 127.0f;
  if (scale <= 0.f) scale = 1e-6f;
  float inv = 1.0f / scale;
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    int v = __float2int_rn(__bfloat162float(xr[i]) * inv);
    qr[i] = (int8_t)max(-127, min(127, v));
  }
  if (threadIdx.x == 0) xs[t] = scale;
}

// ---------------------------------------------------------------- bucket
// grid: 256 blocks (one per expert). Writes d_nb[0], bucket_expert[pos],
// bucket_pair[pos*32 + i], bucket_cnt[pos].
__global__ void k_bucket(const int* __restrict__ topk_ids, int M, int topk,
                         int* __restrict__ d_nb, int* __restrict__ b_exp,
                         int* __restrict__ b_pair, int* __restrict__ b_cnt) {
  int e = blockIdx.x;
  __shared__ int cnt;
  __shared__ int pos;
  if (threadIdx.x == 0) { cnt = 0; b_cnt[e] = 0; }
  __syncthreads();
  int total = M * topk;
  for (int i = threadIdx.x; i < total; i += blockDim.x) {
    if (topk_ids[i] == e) {
      int p = atomicAdd(&cnt, 1);
      if (p < 32) b_pair[e * 32 + p] = i;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && cnt > 0) {
    b_cnt[e] = cnt;
    pos = atomicAdd(d_nb, 1);
    b_exp[pos] = e;
  }
}

// ---------------------------------------------------------------- gate_up
// grid: (128 row-blocks, min(256, M*topk)) ; block: 256 threads (8 warps)
__global__ void k_gate_up(const int8_t* __restrict__ xq, const float* __restrict__ xs,
                          const int8_t* __restrict__ w13, const __nv_bfloat16* __restrict__ w13s,
                          const int* __restrict__ d_nb, const int* __restrict__ b_exp,
                          const int* __restrict__ b_pair, const int* __restrict__ b_cnt,
                          const int* __restrict__ topk_ids,
                          __nv_bfloat16* __restrict__ h, int M, int topk, int K, int I) {
  int by = blockIdx.y;
  if (by >= d_nb[0]) return;
  int e = b_exp[by];
  int cnt = b_cnt[e];

  extern __shared__ char smem_raw[];
  float* sg = (float*)smem_raw;              // [8] per-warp gate
  float* su = sg + 8;                        // [8] per-warp up
  int8_t* sx = (int8_t*)(su + 8);            // [32*K] token vectors (only cnt used)
  float* sxs = (float*)(sx + (size_t)M * K);   // [M]

  int tid = threadIdx.x;
  int lane = tid & 31, warp = tid >> 5;
  // stage quantized x for this bucket
  for (int t = 0; t < cnt; ++t) {
    int tok = b_pair[e * 32 + t] / topk;
    const int8_t* src = xq + (size_t)tok * K;
    int8_t* dst = sx + t * K;
    for (int i = tid; i < K; i += blockDim.x) dst[i] = src[i];
    if (tid == 0) sxs[t] = xs[tok];
  }
  __syncthreads();

  int row_g = blockIdx.x * 4 + (warp & 3);   // 0..511
  int row_u = row_g + I;
  bool is_up = warp >= 4;
  int row = is_up ? row_u : row_g;
  const int8_t* wrow = w13 + ((size_t)e * 2 * I + row) * K;
  float wscale = __bfloat162float(w13s[(size_t)e * 2 * I + row]);

  for (int t = 0; t < cnt; ++t) {
    int acc = 0;
    const int4* wp = (const int4*)wrow;
    const int4* xp = (const int4*)(sx + t * K);
    int nvec = K / 16;                        // 128 for K=2048
    for (int v = lane; v < nvec; v += 32) {
      int4 wv = wp[v];
      int4 xv = xp[v];
      acc = __dp4a(wv.x, xv.x, acc);
      acc = __dp4a(wv.y, xv.y, acc);
      acc = __dp4a(wv.z, xv.z, acc);
      acc = __dp4a(wv.w, xv.w, acc);
    }
    acc = warp_reduce(acc);
    if (lane == 0) {
      float val = (float)acc * wscale * sxs[t];
      if (is_up) su[warp & 3] = val; else sg[warp & 3] = val;
    }
    __syncthreads();
    if (!is_up && warp < 4 && lane == 0) {
      int p = b_pair[e * 32 + t];
      float g = sg[warp & 3], u = su[warp & 3];
      float s = g / (1.0f + expf(-g));
      h[(size_t)(p / topk) * topk * I + (p % topk) * I + row_g] = __float2bfloat16(s * u);
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------- down
// grid: (512, M); block 128 (4 warps). 4 rows per CTA, warp per row.
__global__ void k_down(const __nv_bfloat16* __restrict__ h,
                       const int8_t* __restrict__ w2, const __nv_bfloat16* __restrict__ w2s,
                       const int* __restrict__ topk_ids, const float* __restrict__ topk_w,
                       __nv_bfloat16* __restrict__ out, int M, int topk, int I, int N) {
  int m = blockIdx.y;
  if (m >= M) return;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp;

  extern __shared__ char sm2[];
  int8_t* sh = (int8_t*)sm2;        // [8*I] = 8*512 = 4KB
  float* shs = (float*)(sh + topk * I);

  // quantize h[t][s][:] per slot
  for (int s = 0; s < topk; ++s) {
    float mx = 0.f;
    const __nv_bfloat16* hs = h + ((size_t)m * topk + s) * I;
    for (int i = threadIdx.x; i < I; i += blockDim.x)
      mx = fmaxf(mx, fabsf(__bfloat162float(hs[i])));
    __shared__ float smx[128];
    smx[threadIdx.x] = mx;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
      if (threadIdx.x < st) smx[threadIdx.x] = fmaxf(smx[threadIdx.x], smx[threadIdx.x + st]);
      __syncthreads();
    }
    float scale = smx[0] / 127.0f; if (scale <= 0.f) scale = 1e-6f;
    float inv = 1.0f / scale;
    for (int i = threadIdx.x; i < I; i += blockDim.x) {
      int v = __float2int_rn(__bfloat162float(hs[i]) * inv);
      sh[s * I + i] = (int8_t)max(-127, min(127, v));
    }
    if (threadIdx.x == 0) shs[s] = scale;
    __syncthreads();
  }

  float acc = 0.f;
  for (int s = 0; s < topk; ++s) {
    int e = topk_ids[m * topk + s];
    const int8_t* wrow = w2 + ((size_t)e * N + row) * I;
    float ws = __bfloat162float(w2s[(size_t)e * N + row]);
    int a = 0;
    const int4* wp = (const int4*)wrow;
    const int4* hp = (const int4*)(sh + s * I);
    int nvec = I / 16;                    // 512/16 = 32
    for (int v = lane; v < nvec; v += 32) {
      int4 wv = wp[v];
      int4 hv = hp[v];
      a = __dp4a(wv.x, hv.x, a);
      a = __dp4a(wv.y, hv.y, a);
      a = __dp4a(wv.z, hv.z, a);
      a = __dp4a(wv.w, hv.w, a);
    }
    a = warp_reduce(a);
    if (lane == 0)
      acc += (float)a * ws * shs[s] * topk_w[m * topk + s];
  }
  if (lane == 0) out[(size_t)m * N + row] = __float2bfloat16(acc);
}

// ---------------------------------------------------------------- host
void moe_dp4a(torch::Tensor x, torch::Tensor w13, torch::Tensor w13s,
              torch::Tensor w2, torch::Tensor w2s,
              torch::Tensor topk_ids, torch::Tensor topk_w,
              torch::Tensor xq, torch::Tensor xs,
              torch::Tensor h, torch::Tensor out,
              torch::Tensor d_nb, torch::Tensor b_exp,
              torch::Tensor b_pair, torch::Tensor b_cnt) {
  int M = x.size(0);
  int K = x.size(1);
  int E = w13.size(0);
  int I2 = w13.size(1);          // 2*I
  int I = I2 / 2;
  int N = w2.size(1);
  int topk = topk_ids.size(1);

  cudaMemsetAsync(d_nb.data_ptr<int>(), 0, sizeof(int));
  k_quant_x<<<M, 256>>>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                        xq.data_ptr<int8_t>(), xs.data_ptr<float>(), M, K);
  k_bucket<<<E, 64>>>(topk_ids.data_ptr<int>(), M, topk,
                      d_nb.data_ptr<int>(), b_exp.data_ptr<int>(),
                      b_pair.data_ptr<int>(), b_cnt.data_ptr<int>());

  int gy = M * topk; if (gy > 256) gy = 256;
  int smem1 = 8 * 4 * 2 + M * K + M * 4;  // sg/su + x + scales
  cudaFuncSetAttribute(k_gate_up, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  k_gate_up<<<dim3(128, gy), 256, smem1>>>(
      xq.data_ptr<int8_t>(), xs.data_ptr<float>(),
      w13.data_ptr<int8_t>(), reinterpret_cast<const __nv_bfloat16*>(w13s.data_ptr()),
      d_nb.data_ptr<int>(), b_exp.data_ptr<int>(), b_pair.data_ptr<int>(), b_cnt.data_ptr<int>(),
      topk_ids.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(h.data_ptr()), M, topk, K, I);

  int smem2 = topk * I + topk * 4;
  k_down<<<dim3(N / 4, M), 128, smem2>>>(
      reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
      w2.data_ptr<int8_t>(), reinterpret_cast<const __nv_bfloat16*>(w2s.data_ptr()),
      topk_ids.data_ptr<int>(), topk_w.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, topk, I, N);
}
"""

_CPP = r"""
void moe_dp4a(torch::Tensor x, torch::Tensor w13, torch::Tensor w13s,
              torch::Tensor w2, torch::Tensor w2s,
              torch::Tensor topk_ids, torch::Tensor topk_w,
              torch::Tensor xq, torch::Tensor xs,
              torch::Tensor h, torch::Tensor out,
              torch::Tensor d_nb, torch::Tensor b_exp,
              torch::Tensor b_pair, torch::Tensor b_cnt);
"""

_ext = None


def get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="moe_dp4a_sm80",
            cpp_sources=_CPP,
            cuda_sources=_CUDA,
            functions=["moe_dp4a"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_80"],
            verbose=False,
            build_directory="/data/control/cuda_ext_cache",
        )
    return _ext


def moe_forward(x, w13, w13s, w2, w2s, topk_ids, topk_w, bufs=None):
    """x [M,H] bf16; w13 [E,2I,H] int8; w13s [E,2I] bf16; w2 [E,N,I] int8; w2s [E,N] bf16."""
    M, K = x.shape
    E, I2, _ = w13.shape
    I = I2 // 2
    N = w2.shape[1]
    topk = topk_ids.shape[1]
    dev = x.device
    if bufs is None:
        bufs = {
            "xq": torch.empty(M, K, dtype=torch.int8, device=dev),
            "xs": torch.empty(M, dtype=torch.float32, device=dev),
            "h": torch.empty(M, topk, I, dtype=torch.bfloat16, device=dev),
            "out": torch.empty(M, N, dtype=torch.bfloat16, device=dev),
            "d_nb": torch.empty(1, dtype=torch.int32, device=dev),
            "b_exp": torch.empty(256, dtype=torch.int32, device=dev),
            "b_pair": torch.empty(256 * 32, dtype=torch.int32, device=dev),
            "b_cnt": torch.empty(256, dtype=torch.int32, device=dev),
        }
    get_ext().moe_dp4a(x, w13, w13s, w2, w2s, topk_ids, topk_w,
                       bufs["xq"], bufs["xs"], bufs["h"], bufs["out"],
                       bufs["d_nb"], bufs["b_exp"], bufs["b_pair"], bufs["b_cnt"])
    return bufs["out"], bufs


def ref_forward(x, w13, w13s, w2, w2s, topk_ids, topk_w):
    """Reference in bf16 with dequantized weights (same math, different order)."""
    w13f = w13.float() * w13s.float().unsqueeze(-1)      # [E,2I,H]
    w2f = w2.float() * w2s.float().unsqueeze(-1)         # [E,N,I]
    M, K = x.shape
    topk = topk_ids.shape[1]
    I = w2.shape[2]
    out = torch.zeros(M, w2.shape[1], dtype=torch.float32, device=x.device)
    xf = x.float()
    for m in range(M):
        for s in range(topk):
            e = int(topk_ids[m, s])
            g = xf[m] @ w13f[e, :I].T
            u = xf[m] @ w13f[e, I:].T
            hh = torch.nn.functional.silu(g) * u
            out[m] += float(topk_w[m, s]) * (hh @ w2f[e].T)
    return out.to(torch.bfloat16)
