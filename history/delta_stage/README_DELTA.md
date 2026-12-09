# Qwen4 A100 增量包（相对 BUNDLE_A100_Qwen4_20261207）

本包只含与 `BUNDLE_A100_Qwen4_20261207.tar.gz` **不同或新增**的文件，基线内 570 个文件中 71 个 hash 相同，已跳过；不重复打包旧 `scripts/`、旧 `logs/`、旧 `docs/`。

## 关键新增
- `kernel/qwen4_sm80_ops_v5.cu/.so`：Group-64 W4A8 v5 内核（21,755 B 源码；223,672 B .so）。
- `patches/qwen4_w4a8.py`、`patches/qwen4_fast_int8.py`：W4A8/INT8 挂载与稠密融合。
- `patches/qwen_sparse_attn_backend.py`：`pack_qsa_prefill_kv` 去掉 `output_dtype=q.dtype`，直接打包原生 fp8 KV。
- `patches/qsa_kernel.py`：QSA top-k 环境变量接线。
- `patches/flashinfer_sampling.cuh` + `patches/flashinfer_sampling.cuh.cuda128.original`：FlashInfer JIT 的 CUDA 12.8 兼容修复。
- `scripts/serve_mtp_1m.sh`（FP8 1M+MTP 终版）、`scripts/serve_fp4.sh`（FP4 探针）、`scripts/serve_w4a8.sh`（W4A8）。
- `logs/`：W4A8 / FP4 / FP8 1M+MTP / DET / QSA 关键证据。
- `qapi/qapi_zh.new`：QAPI relay 二进制；`qapi/README.md` 记录当前启动参数。
- `docs/`：最新部署方案、踩坑清单、v5 记录、v6/R6 状态。

## 引擎崩溃原因
第一次非 greedy 请求进入 MTP verify，触发 `flashinfer.top_p_renorm_probs` 的 JIT 编译。JIT 用 `/usr/local/cuda-12.8/bin/nvcc`，但 flashinfer 头文件里的 `cuda::maximum<>` / `cuda::minimum<>` 是 CUDA 13 CCCL 符号；CUDA 12.8 报 `namespace "cuda" has no member "maximum"`，scheduler 退出。不是 OOM，不是权重损坏。修复方式是在 `sampling.cuh` 里用本地 `MaxReduceOp/MinReduceOp` 仿函数替代，并清理 JIT 缓存重启。

## 应用顺序
1. 备份当前 site-packages。
2. 覆盖 `patches/` 下四个 SGLang/FlashInfer 文件到对应路径。
3. 清 `/root/.cache/sglang/jit/sm80/sgl_kernel_jit_speculative_sampling_4_True` 与 `/root/.cache/sglang/.cache/flashinfer/0.7.4/80/cached_ops/sampling`。
4. FP8 基线先跑 `scripts/serve_mtp_1m.sh`；FP4 用 `scripts/serve_fp4.sh`；W4A8 用 `scripts/serve_w4a8.sh`。
5. QAPI 启动参数见 `qapi/README.md`，当前 relay 在 18080，上游 30000。
