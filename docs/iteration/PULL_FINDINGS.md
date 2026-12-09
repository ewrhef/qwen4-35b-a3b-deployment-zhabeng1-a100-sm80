# ZB1_PULL 真实源码分析（2026-12-09 21:35，总控 AI）
原始包：C:\Users\<USER>\Downloads\ZB1_PULL_20261209_132457.tar.gz（2.0MB）
解包目录：`ZHABENG1\PULL2\`（412 个文件，完整。`PULL_20261209\` 那份是半残的，Windows 权限导致，别用）

## 生产真实状态（A 级：进程 cmdline、environ、启动日志）
- 引擎 sglang 1.0.0，torch 2.14.1+cu130，py3.11，CUDA_HOME 指向 12.8，Pod 上没有 nvcc（需要现场编译的东西得先装 nvcc 或改用 torch cpp_extension/triton）
- 启动参数：ctx 800K，MF 0.96，kv fp8_e5m2，`--no-ple-offload-embedding`，`--disable-shared-experts-fusion`，`--disable-prefill-cuda-graph`，`--enable-multimodal`，decode graph max bs 16，CPP/MPT 4096，MRR 16，parser qwen3/qwen3_coder，NEXTN 3/1/4，mamba bf16 80，max_total 800K，replayssm 16，spec-attn decode，attention_backend=flashinfer，page 64，overlap on，stream_interval 1
- 环境变量只设了：LOOP_K=2，LOOPUS_CKPT，TIER=3，QSA_DECODE_TOPK_TORCH=1，QSA_TOPK_TORCH_MAX_ROWS=16384，MOE_CONFIG_FORCE=1，NOOP_BATCH_INVARIANT=1，TILELANG 三项=0
- 显存：权重 55.85GB（含 tier3 INT8 后），MTP 3.40GB，mamba 3.48GB，KV 10.68GB（800K fp8），启动后剩 3.51GB
- 单流真实 decode（68K 上下文，思考中）：**accept len 2.05–2.75（4 个 draft token 的情况下）**，gen 105–142 t/s，读带宽 1.04–1.26 TB/s（A100 峰值 2.0，利用率 52–63%）
- 693 token 的 prefill（已缓存 69K）：889 tok/s，严重偏慢
- radix 对直连请求有命中（cached 69120 / 21888）。QAPI 侧命中为 0 是网关改写前缀导致的

## 魔改生效审计（静态分析结论）
| 项 | 实际状态 | 证据 |
|---|---|---|
| dp4a MoE M1 快路径 | **没生效**：`MOE_DP4A_M1` 默认是 0，生产没设 | w8a8_int8.py 读这个环境变量 |
| hc_mix.py | 装的是 **V6/delta 版（11KB，sha 7a6b4c=bak.v9pre）**，V11 版（17KB）没生效；只认 QWEN4_HC_SMALLM，用的是 `/opt/qwen4_sm80_ops_v4.so` | sha 对比 |
| hyperconnection.py | V6/delta 版（06eef=v9pre），`HC_COMBINE_FAST=1` 默认开 | 同上 |
| HC 实测 | capture 期间 `[hc] calls=500 avg=13.5us rows=4` | 日志 |
| Humming MoE | **没生效**：模块文件在，但 qwen4_exp.py 里没有任何引用，日志里也没有 | grep 结果 |
| W4A8 专家 | 没生效（QWEN4_W4A8_EXPERTS 默认 0） | |
| FP4 KV FA2 | 没生效（QWEN4_SM80_FP4_FA2=0） | |
| QSA paged prefill | 默认开（QWEN4_QSA_PAGED_PREFILL=1），但读的是 v6.so | |
| QSA det topk | QSA_DET_TOPK 默认 1，同时走 torch topk | |
| fast_int8 tier3 | 生效，161 个模块，包括 lm_head 248320×2048 和 MTP 的 fc_embedding/fc_hidden | 日志 |
| LoopUS | 生效：40 个物理层展开为 56 个虚拟层，core L12..27 跑 2 遍，coda 44..55，合并 100 个 LoRA delta，scale 2.0，**dual-stream 关闭** | 日志 |
| MTP index share | 生效（layer [0]） | 日志 |
| draft MoE 配置 | **draft decode 用的是默认 MoE config**（E=256,N=512 那个文件找不到）→ draft 偏慢 | 日志 "Using default MoE kernel config" |
| tokenizer | **在用 slow tokenizer**（日志有警告）→ CPU 侧 TTFT 和吞吐都受影响 | 日志 |
| 多模态 | 走的是 legacy re-tokenize 路径（每次都把整串重新 tokenize） | 日志 |
| shared experts fusion | 被关掉了 | cmdline |
| prefill cuda graph | 被关掉了 | cmdline |
| 可用的 .cu 源码 | sglang_a100 下有 ops v4/v6/v7/v8/v8full/v8hc/v10/v11.cu 和 moe_dp4a.cu；.so 只拉回了 kernel/moe_dp4a.so，/opt/*.so 没拉 | |
- 15 个 MODIFIED 文件里，hc_mix 和 hyperconnection 是 v9pre 版；kernel.py、qwen_sparse_attn_backend.py、fast_int8、loopus_port、w8a8 是另外的版本（可以和 bak 对 sha）
- PLE 权重：`ngram-model-000NN-of-00033.safetensors`，共 33 个分片，软链接到 /opt/models/qwen4-int8-loop/

## 对 ITER_01 的直接含义
1. 好修的现成收益：开 dp4a M1（先修 `_dp4a_buffers`）、补 draft 的 N=512 MoE 配置、fast tokenizer、试开 shared-experts-fusion、prefill graph
2. HC：生产用的是 v4 kernel + V6 Python。V11 的 HC 优化从来没上过线
3. Humming：需要把接入点写进 qwen4_exp.py（MoE forward）
4. 草稿接受率在思考状态下只有 2.0–2.75，草稿重训的收益最大
5. 带宽利用率只有 52–63%，说明 kernel 层面（HC、小 GEMM、launch 开销）还有很大空间
