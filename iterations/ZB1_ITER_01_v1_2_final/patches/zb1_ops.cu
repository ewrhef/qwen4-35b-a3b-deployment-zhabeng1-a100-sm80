// ZB1 自研 sm80 kernel：
//   1) moe_smallm：W8A8 MoE 小 M（1..16 token）decode/verify 快路径（dp4a，按专家分桶，权重只读一遍）
//   2) hc2_mix   ：HyperConnection mix（down GEMV split-K + 确定性 last-block 归约 + up GEMV + sigmoid 门控均值），
//                  M 行共享一次权重读取（旧 v4 kernel 每行重读一次 8MB 权重）
// 编译：patches/build_ext.py（nvcc -O3 -arch=sm_80），由 apply.sh 调用。
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#define ZB1_MAXM 16   // 单次调用最多 token 行数
#define ZB1_MAXC 16   // 单个专家桶最多 token 数（每个 token 对同一专家最多选一次，故 ≤ MAXM）
#define ZB1_MAXTOPK 8
#define ZB1_MAXE 256
#define ZB1_HC_KS 8   // hc2 down 的 K 切分数

__device__ __forceinline__ float zb1_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ int zb1_warp_sum_i(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float zb1_warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ int zb1_dp4a4(const int4 a, const int4 b, int acc) {
  acc = __dp4a(a.x, b.x, acc);
  acc = __dp4a(a.y, b.y, acc);
  acc = __dp4a(a.z, b.z, acc);
  acc = __dp4a(a.w, b.w, acc);
  return acc;
}
__device__ __forceinline__ void zb1_bf16x8(const int4 v, float* f) {
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 t = __bfloat1622float2(b[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

// =====================================================================================
// MoE small-M
// =====================================================================================
// grid: M + 1 blocks, 256 threads。block < M：逐 token 量化 x；最后一个 block：路由分桶。
__global__ void __launch_bounds__(256) k_moe_prep(
    const __nv_bfloat16* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xs,
    const int* __restrict__ ids, int* __restrict__ meta, int* __restrict__ act_exp,
    int* __restrict__ act_cnt, int* __restrict__ pairs, int M, int K, int topk, int E) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (blockIdx.x < M) {
    const int t = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)t * K;
    __shared__ float smax[8];
    float mx = 0.f;
    for (int i = tid * 8; i < K; i += 256 * 8) {
      float f[8];
      zb1_bf16x8(*reinterpret_cast<const int4*>(xr + i), f);
#pragma unroll
      for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(f[j]));
    }
    mx = zb1_warp_max(mx);
    if (lane == 0) smax[warp] = mx;
    __syncthreads();
    if (tid < 32) {
      float v = tid < 8 ? smax[tid] : 0.f;
      v = zb1_warp_max(v);
      if (tid == 0) smax[0] = v;
    }
    __syncthreads();
    const float scale = fmaxf(smax[0], 1e-20f) / 127.f;
    const float inv = 1.f / scale;
    for (int i = tid * 8; i < K; i += 256 * 8) {
      float f[8];
      zb1_bf16x8(*reinterpret_cast<const int4*>(xr + i), f);
      char4 lo, hi;
      lo.x = (signed char)max(-127, min(127, __float2int_rn(f[0] * inv)));
      lo.y = (signed char)max(-127, min(127, __float2int_rn(f[1] * inv)));
      lo.z = (signed char)max(-127, min(127, __float2int_rn(f[2] * inv)));
      lo.w = (signed char)max(-127, min(127, __float2int_rn(f[3] * inv)));
      hi.x = (signed char)max(-127, min(127, __float2int_rn(f[4] * inv)));
      hi.y = (signed char)max(-127, min(127, __float2int_rn(f[5] * inv)));
      hi.z = (signed char)max(-127, min(127, __float2int_rn(f[6] * inv)));
      hi.w = (signed char)max(-127, min(127, __float2int_rn(f[7] * inv)));
      char4* dst = reinterpret_cast<char4*>(xq + (size_t)t * K + i);
      dst[0] = lo;
      dst[1] = hi;
    }
    if (tid == 0) xs[t] = scale;
    return;
  }
  // ---- 路由：按专家分桶（E ≤ 256 = blockDim）
  __shared__ int cnt[ZB1_MAXE];
  __shared__ int posof[ZB1_MAXE];
  __shared__ int slot_of[ZB1_MAXM * ZB1_MAXTOPK];
  __shared__ int wtot[8];
  const int P = M * topk;
  cnt[tid] = 0;
  __syncthreads();
  int my_e = -1;
  if (tid < P) {
    const int e = ids[tid];
    if (e >= 0 && e < E) {
      my_e = e;
      slot_of[tid] = atomicAdd(&cnt[e], 1);
    }
  }
  __syncthreads();
  const bool flag = (tid < E) && cnt[tid] > 0;
  const unsigned m = __ballot_sync(0xffffffffu, flag);
  const int rank = __popc(m & ((1u << lane) - 1u));
  if (lane == 0) wtot[warp] = __popc(m);
  __syncthreads();
  int off = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) off += (w < warp) ? wtot[w] : 0;
  if (flag) {
    const int pos = off + rank;
    posof[tid] = pos;
    act_exp[pos] = tid;
    act_cnt[pos] = cnt[tid];
  }
  if (tid == 0) {
    int tot = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += wtot[w];
    meta[0] = tot;
  }
  __syncthreads();
  if (my_e >= 0) pairs[posof[my_e] * ZB1_MAXC + slot_of[tid]] = tid;
}

// grid: (I/16, M*topk)，256 threads。每个 block 处理一个活跃专家的 16 个输出行（gate 行和 up 行成对），
// 该专家桶里的所有 token 共享一次权重读取。动态 smem = MAXC*K 字节。
__global__ void __launch_bounds__(256) k_moe_gate_up(
    const int8_t* __restrict__ xq, const float* __restrict__ xs, const int8_t* __restrict__ w13,
    const float* __restrict__ w13s, const int* __restrict__ meta, const int* __restrict__ act_exp,
    const int* __restrict__ act_cnt, const int* __restrict__ pairs, __nv_bfloat16* __restrict__ h,
    int K, int I, int topk) {
  const int b = blockIdx.y;
  if (b >= meta[0]) return;
  extern __shared__ int4 zb1_smem4[];
  int8_t* sx = reinterpret_cast<int8_t*>(zb1_smem4);
  __shared__ float sxs[ZB1_MAXC];
  __shared__ int spair[ZB1_MAXC];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int e = act_exp[b];
  const int cnt = act_cnt[b];
  if (tid < cnt) {
    const int p = pairs[b * ZB1_MAXC + tid];
    spair[tid] = p;
    sxs[tid] = xs[p / topk];
  }
  __syncthreads();
  const int KV = K >> 4;  // 每行 int4 个数
  for (int idx = tid; idx < cnt * KV; idx += 256) {
    const int c = idx / KV, v = idx - c * KV;
    zb1_smem4[idx] = reinterpret_cast<const int4*>(xq + (size_t)(spair[c] / topk) * K)[v];
  }
  __syncthreads();
  const int4* sxv = zb1_smem4;
#pragma unroll 1
  for (int j = 0; j < 2; ++j) {
    const int row = blockIdx.x * 16 + warp * 2 + j;
    if (row >= I) break;
    const int4* wg = reinterpret_cast<const int4*>(w13 + ((size_t)e * 2 * I + row) * K);
    const int4* wu = reinterpret_cast<const int4*>(w13 + ((size_t)e * 2 * I + I + row) * K);
    int ag[ZB1_MAXC], au[ZB1_MAXC];
#pragma unroll
    for (int c = 0; c < ZB1_MAXC; ++c) ag[c] = au[c] = 0;
    for (int v = lane; v < KV; v += 32) {
      const int4 g = __ldg(wg + v);
      const int4 u = __ldg(wu + v);
#pragma unroll
      for (int c = 0; c < ZB1_MAXC; ++c) {
        if (c < cnt) {
          const int4 xv = sxv[c * KV + v];
          ag[c] = zb1_dp4a4(g, xv, ag[c]);
          au[c] = zb1_dp4a4(u, xv, au[c]);
        }
      }
    }
    const float sg = w13s[(size_t)e * 2 * I + row];
    const float su = w13s[(size_t)e * 2 * I + I + row];
#pragma unroll
    for (int c = 0; c < ZB1_MAXC; ++c) {
      if (c < cnt) {
        const int gi = zb1_warp_sum_i(ag[c]);
        const int ui = zb1_warp_sum_i(au[c]);
        if (lane == 0) {
          const float gv = (float)gi * sg * sxs[c];
          const float uv = (float)ui * su * sxs[c];
          h[(size_t)spair[c] * I + row] = __float2bfloat16(gv / (1.f + __expf(-gv)) * uv);
        }
      }
    }
  }
}

// grid: (M, N/16)，256 threads。每个 block：一个 token 的 16 个输出列；8 个 warp 先各自量化一个 slot 的 h，
// 再每个 warp 算 2 列（对 topk 个 slot 求和）。x 维是 token，y 维是列块，使同一列块的所有 token 相邻调度，共享 L2 里的 W2 行。
__global__ void __launch_bounds__(256) k_moe_down(
    const __nv_bfloat16* __restrict__ h, const int8_t* __restrict__ w2, const float* __restrict__ w2s,
    const int* __restrict__ ids, const float* __restrict__ tw, __nv_bfloat16* __restrict__ out,
    int topk, int I, int N, int E) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ int4 sh4[ZB1_MAXTOPK * 1024 / 16];
  __shared__ float shs[ZB1_MAXTOPK];
  __shared__ int sexp[ZB1_MAXTOPK];
  __shared__ float stw[ZB1_MAXTOPK];
  int8_t* sh = reinterpret_cast<int8_t*>(sh4);
  for (int s = warp; s < topk; s += 8) {
    const int e = ids[t * topk + s];
    const bool valid = (e >= 0 && e < E);
    if (valid) {
      const __nv_bfloat16* hr = h + ((size_t)t * topk + s) * I;
      float mx = 0.f;
      for (int i = lane * 8; i < I; i += 256) {
        float f[8];
        zb1_bf16x8(*reinterpret_cast<const int4*>(hr + i), f);
#pragma unroll
        for (int q = 0; q < 8; ++q) mx = fmaxf(mx, fabsf(f[q]));
      }
      mx = zb1_warp_max(mx);
      const float scale = fmaxf(mx, 1e-20f) / 127.f;
      const float inv = 1.f / scale;
      for (int i = lane * 8; i < I; i += 256) {
        float f[8];
        zb1_bf16x8(*reinterpret_cast<const int4*>(hr + i), f);
        char4 lo, hi;
        lo.x = (signed char)max(-127, min(127, __float2int_rn(f[0] * inv)));
        lo.y = (signed char)max(-127, min(127, __float2int_rn(f[1] * inv)));
        lo.z = (signed char)max(-127, min(127, __float2int_rn(f[2] * inv)));
        lo.w = (signed char)max(-127, min(127, __float2int_rn(f[3] * inv)));
        hi.x = (signed char)max(-127, min(127, __float2int_rn(f[4] * inv)));
        hi.y = (signed char)max(-127, min(127, __float2int_rn(f[5] * inv)));
        hi.z = (signed char)max(-127, min(127, __float2int_rn(f[6] * inv)));
        hi.w = (signed char)max(-127, min(127, __float2int_rn(f[7] * inv)));
        char4* dst = reinterpret_cast<char4*>(sh + s * I + i);
        dst[0] = lo;
        dst[1] = hi;
      }
      if (lane == 0) shs[s] = scale;
    }
    if (lane == 0) {
      sexp[s] = valid ? e : -1;
      stw[s] = tw[t * topk + s];
    }
  }
  __syncthreads();
  const int IV = I >> 4;
#pragma unroll 1
  for (int j = 0; j < 2; ++j) {
    const int n = blockIdx.y * 16 + warp * 2 + j;
    if (n >= N) break;
    float acc = 0.f;
    for (int s = 0; s < topk; ++s) {
      const int e = sexp[s];
      if (e < 0) continue;
      const int4* wr = reinterpret_cast<const int4*>(w2 + ((size_t)e * N + n) * I);
      const int4* hv = reinterpret_cast<const int4*>(sh + s * I);
      int a = 0;
      for (int v = lane; v < IV; v += 32) a = zb1_dp4a4(__ldg(wr + v), hv[v], a);
      acc += (float)a * (w2s[(size_t)e * N + n] * shs[s] * stw[s]);
    }
    acc = zb1_warp_sum(acc);
    if (lane == 0) out[(size_t)t * N + n] = __float2bfloat16(acc);
  }
}

static void zb1_check(bool c, const char* m) { TORCH_CHECK(c, "[zb1] ", m); }
static bool zb1_al16(const at::Tensor& t) { return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0; }

void moe_smallm(const at::Tensor& x, const at::Tensor& w13, const at::Tensor& w13s, const at::Tensor& w2,
                const at::Tensor& w2s, const at::Tensor& ids, const at::Tensor& tw, const at::Tensor& xq,
                const at::Tensor& xs, const at::Tensor& meta, const at::Tensor& act_exp,
                const at::Tensor& act_cnt, const at::Tensor& pairs, const at::Tensor& h,
                const at::Tensor& out) {
  const int M = (int)x.size(0), K = (int)x.size(1);
  const int E = (int)w13.size(0), I = (int)(w13.size(1) / 2), N = (int)w2.size(1);
  const int topk = (int)ids.size(1);
  zb1_check(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2, "x");
  zb1_check(M >= 1 && M <= ZB1_MAXM, "M");
  zb1_check(w13.scalar_type() == at::kChar && w13.is_contiguous() && w13.size(2) == K, "w13");
  zb1_check(w2.scalar_type() == at::kChar && w2.is_contiguous() && w2.size(0) == E && w2.size(2) == I, "w2");
  zb1_check(w13s.scalar_type() == at::kFloat && w13s.is_contiguous() && w13s.numel() == (int64_t)E * 2 * I, "w13s");
  zb1_check(w2s.scalar_type() == at::kFloat && w2s.is_contiguous() && w2s.numel() == (int64_t)E * N, "w2s");
  zb1_check(ids.scalar_type() == at::kInt && ids.is_contiguous() && ids.size(0) == M, "ids");
  zb1_check(tw.scalar_type() == at::kFloat && tw.is_contiguous() && tw.numel() == (int64_t)M * topk, "tw");
  zb1_check(topk >= 1 && topk <= ZB1_MAXTOPK && E <= ZB1_MAXE, "topk/E");
  zb1_check(K % 2048 == 0 && (size_t)ZB1_MAXC * K <= 48 * 1024 - 1024, "K");
  zb1_check(I % 256 == 0 && I <= 1024 && N == K && N % 16 == 0, "I/N");
  zb1_check(xq.numel() >= (int64_t)ZB1_MAXM * K && xs.numel() >= ZB1_MAXM && meta.numel() >= 1, "bufs");
  zb1_check(act_exp.numel() >= (int64_t)M * topk && act_cnt.numel() >= (int64_t)M * topk &&
                pairs.numel() >= (int64_t)M * topk * ZB1_MAXC && h.numel() >= (int64_t)M * topk * I,
            "bufs2");
  zb1_check(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == M && out.size(1) == N, "out");
  zb1_check(zb1_al16(x) && zb1_al16(w13) && zb1_al16(w2) && zb1_al16(xq) && zb1_al16(h), "align16");
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  k_moe_prep<<<M + 1, 256, 0, st>>>(
      (const __nv_bfloat16*)x.data_ptr(), (int8_t*)xq.data_ptr(), (float*)xs.data_ptr(), (const int*)ids.data_ptr(),
      (int*)meta.data_ptr(), (int*)act_exp.data_ptr(), (int*)act_cnt.data_ptr(), (int*)pairs.data_ptr(), M, K, topk, E);
  k_moe_gate_up<<<dim3(I / 16, M * topk), 256, ZB1_MAXC * K, st>>>(
      (const int8_t*)xq.data_ptr(), (const float*)xs.data_ptr(), (const int8_t*)w13.data_ptr(),
      (const float*)w13s.data_ptr(), (const int*)meta.data_ptr(), (const int*)act_exp.data_ptr(),
      (const int*)act_cnt.data_ptr(), (const int*)pairs.data_ptr(), (__nv_bfloat16*)h.data_ptr(), K, I, topk);
  k_moe_down<<<dim3(M, N / 16), 256, 0, st>>>(
      (const __nv_bfloat16*)h.data_ptr(), (const int8_t*)w2.data_ptr(), (const float*)w2s.data_ptr(),
      (const int*)ids.data_ptr(), (const float*)tw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), topk, I, N, E);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =====================================================================================
// HC2 mix
// =====================================================================================
// down：grid (LR/8, KS)，256 threads；warp w 负责输出 n = nt*8+w 在 K 分块 ks 上的部分和（全部 M 行）。
// 最后到达的 block 按固定顺序（ks=0..KS-1）归约部分和 → 确定性；计数器自清零 → 可进 CUDA graph。
__global__ void __launch_bounds__(256) k_hc2_down(
    const __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ wd, float* __restrict__ part,
    int* __restrict__ counter, float* __restrict__ t2, int M, int K, int LR, float inv_hc) {
  extern __shared__ int4 zb1_smem4[];
  const int nt = blockIdx.x, ks = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int chunk = K / ZB1_HC_KS, CV = chunk >> 3, k0 = ks * chunk;
  for (int idx = tid; idx < M * CV; idx += 256) {
    const int m = idx / CV, v = idx - m * CV;
    zb1_smem4[idx] = reinterpret_cast<const int4*>(xn + (size_t)m * K + k0)[v];
  }
  __syncthreads();
  const int n = nt * 8 + warp;
  float acc[ZB1_MAXM];
#pragma unroll
  for (int m = 0; m < ZB1_MAXM; ++m) acc[m] = 0.f;
  const int4* wr = reinterpret_cast<const int4*>(wd + (size_t)n * K + k0);
  for (int v = lane; v < CV; v += 32) {
    float w[8];
    zb1_bf16x8(__ldg(wr + v), w);
#pragma unroll
    for (int m = 0; m < ZB1_MAXM; ++m) {
      if (m < M) {
        float xf[8];
        zb1_bf16x8(zb1_smem4[m * CV + v], xf);
#pragma unroll
        for (int q = 0; q < 8; ++q) acc[m] = fmaf(w[q], xf[q], acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < ZB1_MAXM; ++m) {
    if (m < M) {
      const float s = zb1_warp_sum(acc[m]);
      if (lane == 0) part[((size_t)ks * ZB1_MAXM + m) * LR + n] = s;
    }
  }
  __threadfence();
  __syncthreads();
  __shared__ int is_last;
  if (tid == 0) is_last = (atomicAdd(&counter[nt], 1) == ZB1_HC_KS - 1);
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  for (int idx = tid; idx < M * 8; idx += 256) {
    const int m = idx >> 3, nn = nt * 8 + (idx & 7);
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < ZB1_HC_KS; ++k) s += __ldcg(part + ((size_t)k * ZB1_MAXM + m) * LR + nn);
    const float a = s * inv_hc;
    t2[(size_t)m * LR + nn] = a / (1.f + __expf(-a));
  }
  if (tid == 0) counter[nt] = 0;
}

// up：grid (HS/8)，256 threads；warp 负责列 j，lane 负责 lowrank 的 8 个元素（LR == 256），4 个分支一次读完。
__global__ void __launch_bounds__(256) k_hc2_up(
    const float* __restrict__ t2, const __nv_bfloat16* __restrict__ wu, const __nv_bfloat16* __restrict__ xn,
    __nv_bfloat16* __restrict__ out, int M, int HS, float inv_hc) {
  constexpr int LR = 256, HC = 4;
  __shared__ float4 st2[ZB1_MAXM * LR / 4];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int idx = tid; idx < M * LR / 4; idx += 256) st2[idx] = __ldcg(reinterpret_cast<const float4*>(t2) + idx);
  __syncthreads();
  const int j = blockIdx.x * 8 + warp;
  if (j >= HS) return;
  float w[HC][8];
#pragma unroll
  for (int g = 0; g < HC; ++g) zb1_bf16x8(__ldg(reinterpret_cast<const int4*>(wu + ((size_t)g * HS + j) * LR) + lane), w[g]);
  float res = 0.f;
#pragma unroll 1
  for (int m = 0; m < M; ++m) {
    const float4 a0 = st2[(m * LR + lane * 8) / 4];
    const float4 a1 = st2[(m * LR + lane * 8) / 4 + 1];
    float total = 0.f;
#pragma unroll
    for (int g = 0; g < HC; ++g) {
      float d = a0.x * w[g][0] + a0.y * w[g][1] + a0.z * w[g][2] + a0.w * w[g][3] + a1.x * w[g][4] + a1.y * w[g][5] +
                a1.z * w[g][6] + a1.w * w[g][7];
      d = zb1_warp_sum(d);
      const float xv = __bfloat162float(xn[(size_t)m * HC * HS + (size_t)g * HS + j]);
      total += xv / (1.f + __expf(-d));
    }
    if (lane == m) res = total;
  }
  if (lane < M) out[(size_t)lane * HS + j] = __float2bfloat16(res * inv_hc);
}

void hc2_mix(const at::Tensor& xn, const at::Tensor& wd, const at::Tensor& wu, const at::Tensor& part,
             const at::Tensor& counter, const at::Tensor& t2, const at::Tensor& out, int64_t hc, int64_t hs) {
  const int M = (int)xn.size(0), K = (int)xn.size(1), LR = (int)wd.size(0);
  zb1_check(xn.is_cuda() && xn.scalar_type() == at::kBFloat16 && xn.is_contiguous() && xn.dim() == 2, "xn");
  zb1_check(M >= 1 && M <= ZB1_MAXM, "M");
  zb1_check(hc == 4 && K == hc * hs && K % (ZB1_HC_KS * 256) == 0 && hs % 8 == 0, "shape");
  zb1_check((size_t)ZB1_MAXM * (K / ZB1_HC_KS) * 2 <= 48 * 1024, "smem");
  zb1_check(LR == 256 && wd.scalar_type() == at::kBFloat16 && wd.is_contiguous() && wd.size(1) == K, "wd");
  zb1_check(wu.scalar_type() == at::kBFloat16 && wu.is_contiguous() && wu.size(0) == K && wu.size(1) == LR, "wu");
  zb1_check(part.numel() >= (int64_t)ZB1_HC_KS * ZB1_MAXM * LR && counter.numel() >= LR / 8 &&
                counter.scalar_type() == at::kInt && t2.numel() >= (int64_t)ZB1_MAXM * LR,
            "bufs");
  zb1_check(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == M && out.size(1) == hs, "out");
  zb1_check(zb1_al16(xn) && zb1_al16(wd) && zb1_al16(wu) && zb1_al16(t2), "align16");
  const c10::cuda::CUDAGuard guard(xn.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const float inv = 1.f / (float)hc;
  k_hc2_down<<<dim3(LR / 8, ZB1_HC_KS), 256, (size_t)M * (K / ZB1_HC_KS) * 2, st>>>(
      (const __nv_bfloat16*)xn.data_ptr(), (const __nv_bfloat16*)wd.data_ptr(), (float*)part.data_ptr(),
      (int*)counter.data_ptr(), (float*)t2.data_ptr(), M, K, LR, inv);
  k_hc2_up<<<(int)(hs / 8), 256, 0, st>>>((const float*)t2.data_ptr(), (const __nv_bfloat16*)wu.data_ptr(),
                                          (const __nv_bfloat16*)xn.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M,
                                          (int)hs, inv);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
