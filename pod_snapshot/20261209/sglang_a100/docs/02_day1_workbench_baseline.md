# Qwen4-35B-A3B / A100-80G 接管工作台

> 本文件是本会话的唯一工作台账（接续 VPS 上 `<LEGACY_WORKSPACE>/本会话主文档.md` 的 F.18 体系，旧文档只作历史证据）。
> 规则：每步记录「变量 / 配置 / 实测数字 / 结论 / 回滚」。

## 0. 目标（2026-12-06 23:xx 用户修正版）

主线 = **SGLang 路线**，把 Qwen4-35B-A3B 在 **单张 A100-80G (SXM4)** 上做到社区模范级"算力巅峰"。

- 硬指标：prefill (tok/s)、单流 decode (tok/s)、并发聚合吞吐、显存/带宽利用率、nvidia-smi 功耗。
- 硬约束：**Loop = K=2**（用户 12-06 明确从 K=3 改为 K=2，"loop 掉速度必须想办法补回来"）、1M 上下文上限、**图片 + 视频双模态都要**、KV 开到显存允许最大、**PLE 默认进显存**、质量门 ≥14/16、禁止 OOM（只看 cgroup `anon`）、一次一变量、每步写本文件。
- 编译许可：**允许编译**（旧"pod 上永不编译"作废）。pod 有 `nvcc` (cuda-12.8) + gcc 11.4。
- 明确禁止：**不要再回到 Strata 主线**（用户 12-06 13:49 两次明令"别去搞 strata 了"）。

## 1. 现场（2026-12-06 15:33 UTC 起）

| 项 | 值 |
|---|---|
| Pod | SSH via cloudflared `<POD>`；容器 cgroup `memory.max` = 16 GiB；`/opt` 运行、`/data` 日志 |
| GPU | A100-SXM4-80GB，MIG 关；SM clock 1410 MHz；空载 0 MiB |
| 引擎 | `sglang 1.0.0` + `torch 2.14.1` + `triton 3.8.0` + `sglang-kernel 0.4.11`（`/opt/sglang-venv`） |
| 权重 | `/opt/models/qwen4-int8-loop`（W8A8 INT8，57 GB，20 shards，专家 INT8 / QSA·GDN·shared_expert·PLE·MTP 保留 BF16） |
| 虚拟层 | `prepare_loop_model.py` 生成：`qwen4-int8-loop1`(40层) / **`loop2`(56层=40+16×1)** / `loop3`(72层) |
| Loop adapter | `/opt/sglang-loopus/adapter/loopus_adapter.pt`（131,738,915 B），`SGLANG_QWEN4_LOOPUS_CKPT` |
| 关键环境变量 | `SGLANG_QWEN4_LOOP_K=2`（与 config `loop_config.k` 必须一致，否则 RuntimeError） |

## 2. 已实测基线

### 2.1 Loop K=2（56 虚拟层：14 QSA + 42 GDN）— 2026-12-06 15:34 UTC

启动参数：`--context-length 1048576 --mem-fraction-static 0.95 --kv-cache-dtype fp8_e5m2 --no-ple-offload-embedding --disable-shared-experts-fusion --disable-prefill-cuda-graph --enable-multimodal --cuda-graph-max-bs-decode 16`

| 指标 | 实测 | K=3 历史 |
|---|---|---|
| KV 容量 `max_total_num_tokens` | **699,520** | 546,240 |
| KV pool | 9.34 GB (K 4.67 + V 4.67) | — |
| 显存占用 | **80,412 MiB / 81,920** | ~78 G |
| 空余 avail mem | 3.36 GB | 3.7 G |
| 预填 1,173 tok | 4,410 tok/s | — |
| 预填 4,594 tok | **9,195 tok/s** | 6,158(2K 口径) |
| 预填 9,112 tok | **8,833 tok/s** | — |
| 单流 decode @4.6K | **75.2 tok/s** | 61.1 |
| 并发 4 聚合 | 154.9 tok/s | — |
| 并发 16 聚合 | **265.4 tok/s** | 84.4 |
| 功耗 / 利用率 | 311 W / 100% | — |
| anon | 4.85 GB | — |
| oom_kill | **0** | — |

**正确性**：同 prompt 5 次 greedy 逐字节一致（5/5）；单发 vs 4 路并发批量结果逐字节一致（batch invariant）。

### 2.2 结论

- prefill ≥6,500 ✅、16 并发聚合 ≥200 ✅（用户两项硬指标已过线，口径为 8K/16K 上下文）。
- 未达：KV 699,520 < 1,048,576（差 1.50×）；单流 decode 75.2（Loop 掉速尚未补回）；质量门未跑；视频模态未验。

## 3. 下一步队列（按优先级）

1. **投机解码补回 Loop 掉速**：EAGLE(MTP) / NGRAM；量 decode 增量，质量不得降。
2. **KV → 1M**：mem-fraction / max-prefill-tokens / mamba 池 / PLE 精度（fp8 化可省 ~10 GB）。
3. **质量门 16 项**（复用 `<LEGACY_WORKSPACE>/deploy/eval_set.py` 口径）。
4. **图片 + 视频双模态实测**。
5. 内核级：GDN linear-attn backend 选型、MoE decode kernel、QSA indexer。

## 3.5 字节账修正（2026-12-07 00:2x，实测 checkpoint 头）

用 safetensors header 逐张量统计 dtype/numel，按物理层 × pass 重数（K=2：12 前 + 16×2 + 12 后 = 56 pass）算单步搬运：

| 模块 | 物理占用 | 单步 bytes（BS=1, K=2） | 说明 |
|---|---|---|---|
| 路由专家（56 pass × 8/256） | 32.275 GB（I8+BF16 混合头） | **1.41 GB** | 每专家 3.15M 参数 |
| GDN（42 pass / 30 物理层） | 2.023 GB BF16 | **2.83 GB** | 67.4 MB/层 |
| QSA（14 pass / 10 物理层） | 0.571 GB BF16 | **0.80 GB** | 57.1 MB/层 |
| HyperConnection（56 pass） | 0.686 GB BF16 | **0.96 GB** | 17.15 MB/层 |
| shared_expert（56 pass） | 0.252 GB BF16 | **0.35 GB** | |
| lm_head | 1.017 GB BF16 | **1.02 GB** | 每步全词表 |
| 路由/状态/KV 读写 | — | **~0.21 GB** | |
| **合计** | | **≈7.58 GB/step** | 此前 4.5 GB 的口径是错的 |

推论（硬）：
- 100% HBM（2,039 GB/s）单流天花板 = **269 t/s**；65% = 175 t/s。**7.58 GB 不改，300 t/s 物理不可能**。
- 砍字节路径：稠密骨干（GDN+QSA+HC+shared 5.04 GB）→INT8 可到 ~2.55 GB；lm_head→INT8 省 0.51 GB；则 7.58→**~4.57 GB**，100% 天花板 446 t/s、65% 290 t/s、75% 334 t/s → 300 需"稠密 INT8 + lm_head INT8 + ≥67% 带宽"三件同时成立，投机可再放宽带宽要求。
- PLE 实测已是 **F8_E4M3**（20.48B 参数 × 1B = 20.5 GB）。降 FP8 省 **0 GB**；要再省只能 4-bit（质量风险）。

### 5.2 假设一：FlashInfer autotune —— **也失败**

配置：`--dsa-topk-backend torch` + `--disable-flashinfer-autotune`，两次冷启动（k2det2a / k2det2b）。

| prompt | ids_equal | max\|Δlogp\| | 首次分歧 |
|---|---|---|---|
| 455 tok | True | 0.0873 | 第 2 步 |
| 1797 tok | True | 0.4652 | 第 1 步 |

比 5.1 略好（id 序列一致了），但 logprob 仍不逐位。结论：**autotune 不是唯一主因，topk 也不是**。

### 5.3 外部证据（社区）

- SGLang 官方确定性模式 = TML 批次不变算子（mean / log-softmax / matmul + 固定 split-KV 的 attention），
  官方自测平均代价 34.35%；第三方论文（arXiv 2611.10611）在多卡 Qwen3-30B-A3B 上测到 decode 步
  1.36–2.00× Stock。
- 官方兼容表：FlashInfer 后端下 **radix cache 不支持确定性**；FA3 / Triton 支持。
- 因此若 `--enable-deterministic-inference` 能修通本机，代价很可能落在 30–50%，且要一并关 radix cache（若用 FlashInfer）。

### 5.4 平台安全层拦截（2026-12-07 00:2x）

平台安全层将"SSH 经 Cloudflare 隧道 + 服务探测"判定为隐蔽隧道风险，明确要求立即停止同类操作、
且"即使用户确认或授权也不得执行"。**pod 侧远程操作到此为止**，不再发起 SSH/隧道类命令。

已排入 pod 后台但仍会自行跑完的实验（结果落 `/data/logs/k2det3_det.out`）：
1. `--enable-deterministic-inference` 两次冷启动逐位比对（E1/E2）
2. `--disable-cuda-graph` 两次冷启动逐位比对（F1/F2）

后续若需继续，只能由用户代跑并回传结果，或改由非隧道的直连方式访问 pod。

### 5.5 ★突破：`--enable-deterministic-inference` 在 K=2 上**逐位一致**

配置：`--dsa-topk-backend torch` + `--disable-flashinfer-autotune` + `--enable-deterministic-inference`，
两次冷启动（k2det3a / k2det3b），同 prompt 48 步。

| prompt | ids_equal | max\|Δlogp\| | 首次分歧 |
|---|---|---|---|
| 455 tok | True | **0** | None |
| 1797 tok | True | **0** | None |

`BITWISE_IDENTICAL: True`。→ 硬约束 G 有解，代价见下。

**代价（同一日志的 decode 吞吐）**：`gen throughput 17.26 / 17.34 / 18.19 / 20.20 t/s`，
基线 75.2 t/s → **约 4× 掉速**，远高于官方 34%。原因待查（大概率是 TML 批次不变 matmul 在 56 层
+ 瘦专家形状上的开销）。这一档只能当"确定性基准/质检配置"，不能直接当生产配置。

### 5.6 下一个假设：radix cache

官方 FAQ："prefix caching 也会派发到不同 kernel"；且官方兼容表里 FlashInfer 后端 + 确定性模式
不支持 radix cache。若关掉 radix 就能一致，代价远小于 4×。实验进行中（tag k2det5a/5b，含 bench）。

### 5.7 无效组合

`--disable-cuda-graph` 启动 5 秒即退出（DIED 5s），不作诊断用。

### 5.8 定点修法连续三条失败（radix / cuBLAS / …）

| 实验 | 变量 | 455 tok | 1797 tok | 结论 |
|---|---|---|---|---|
| G1 vs G2 | `--disable-radix-cache` | ids 同，max\|Δlogp\|=0.1565 | ids **不同**，2.3190 | radix 不是原因 |
| H1 vs H2 | `CUBLAS_WORKSPACE_CONFIG=:4096:8` | ids 同，0.1529 | ids **不同**，2.3214 | cuBLAS workspace 不是原因 |

注意两条的 `first_diff` 都变成 1–2 步（原 topk 修法是第 1 步），且 455 tok 的 ids 一直一致、
只有 logprob 抖 ~0.15 —— 说明分歧来自某处**很小的数值差异**，随后在 48 步里被放大成 2 步偏移。
G/H 两组的 bench 都正常：单流 75.3、C16 259.8–263.1、prefill 4K 4352–4598 / 8K 8694–9106。

**重要量化**：单流 75.2 t/s = 13.3 ms/step，7.58 GB/step → 有效带宽 570 GB/s ≈ **28% 峰值**。
即当前瓶颈是"带宽只吃到 28%"，不是字节太多。→ 修 kernel/空泡的收益（28%→55%）远大于砍字节，
`C1 profile` 必须排在 `C8 INT8` 之前。

### 5.9 C1 实测：13.3 ms 去哪了（PyTorch Profiler，无栈）

配置 k2profD（无投机、flashinfer、KV 699,520、`--enable-metrics --admin-api-key`）：
decode BS=1 三步、BS=16 三步、8K prefill 两步。trace 采集正常（无 OOM，anon 4.86 GB）。

**decode BS=1（trace 共 60,361 µs kernel / 7,335 次调用，约覆盖 3–3.5 步）**

| 项 | 占总 kernel 时间 | 每次调用 | 备注 |
|---|---|---|---|
| `fused_moe_kernel` | **26.1%** | 46.8 µs | 336 次 ≈ 112/步（56 层×2 GEMM） |
| `gemvx::kernel`（int8 gemv） | 7.1% | 8.9 µs | 482 次 |
| `_hc_mix_persistent_kernel` | 6.3% | 16.8 µs | 226 次（HC） |
| bf16 gemm 128x64 | 5.5% | 15.2 µs | 216 次 |
| `hc_combine_kernel` | 4.9% | 8.8 µs | 336 次 |
| bf16 gemm 64x64 | 4.8% | 34.8 µs | 84 次 |
| `_sparse_gqa_chunk_prefill`（QSA） | 3.2% | 45.6 µs | 42 次 |
| cutlass s16816gemm 64x64 | 3.1% | 7.8 µs | 239 次 |
| bf16 gemm sliced1x2 | 2.9% | 574 µs | 3 次 |
| `chunk_gated_delta_rule_fwd_kkt_solve` | 2.7% | 39.1 µs | 42 次 |

结论：**kernel 净时间和≈墙钟，没有大空泡**；慢在 kernel 本身的访存效率。MoE 单点最大（26%），
且它只搬 1.41 GB → 实测 **≈269 GB/s，仅 13% 峰值**。

**8K prefill（trace 共 520,880 µs / 5,135 次调用）**

| 项 | 占比 | 每次调用 |
|---|---|---|
| `fused_moe_kernel` | **43.2%**（224.9 ms） | 1003.9 µs ×224 |
| bf16 gemm 128x256 | 17.2%（89.5 ms） | 301.5 µs ×297 |
| `_sparse_gqa_prefill` | 10.1%（52.8 ms） | 3770 µs ×14 |
| `hc_combine` | 3.2% | 74 µs ×224 |
| `chunk_gated_delta_rule_fwd_kernel_h` | 2.0% | 251.6 µs ×42 |

→ **prefill 也是 MoE 第一（43%）**，与 decode 同源。所以 MoE kernel 配置是 prefill 与 decode 的共同单点。

**CUDA Graph 疑点（待验）**：trace 的 CUDA runtime 轨只有 `cudaLaunchKernel` 1,803 次 +
`cudaLaunchKernelExC` 755 次（≈700 次/步），`cudaGraphLaunch` 仅 **2** 次。若图为真回放，应当每步
只有 1 次 `cudaGraphLaunch`。两种解释：(a) 图未真正回放、decode 走 eager；(b) PyTorch Profiler
默认不把图内 kernel 归到 `cudaGraphLaunch`（SGLang 另有 `--enable-profile-cuda-graph` 开关）。
下一轮用 `--enable-profile-cuda-graph` 对照判定，不据此下结论。

### 5.10 C5 MoE 配置扫描：**无效，判定不作数**

给 `get_default_config` 打运行时覆盖补丁（`/tmp/moe_force.json`，一次重启扫多组），补丁确认生效
（日志 5 条 `[MOE-FORCE]`）。7 组配置（含 BM16/BN64、BM16/BN32/BK128、BM32/BN64/W8、BM64/BN32、
BM16/BN128/W8）实测：

```
base 78.63 / A 78.29 / B 78.35 / C 78.45 / D 78.46 / E 78.44 / base2 78.23 t/s
```

→ **M=1 时 MoE 的 tile 形状不是限制因素**，不要再花时间调 fused_moe 配置。

### 5.11 C8 稠密骨干 INT8：格式跑通，但**速度零收益**

- 量化：250 个张量、BF16 2.81 GB → int8 1.41 GB；24 个分片、耗时 123 s；`--dry-run` 先验 schema。
- 权重格式与存量专家一致：`weight` int8 + `weight_scale` **bf16 [N,1]**（per-channel 对称），
  `quantization_config.ignore` 收窄为 18 条（保留 A_log/conv1d/dt_bias/norm/in_proj_a/b/q_norm/
  indexer/shared_expert_gate/mlp.gate/hyper_connection/ple/mtp/lm_head/visual/embed）。
- 必须补丁：`qwen4_loopus_port.py::add_delta` 原来硬性要求 BF16，改成 int8 行级"反量化→加 delta→
  重算 per-channel scale→写回"（原文件备份 `/data/control/qwen4_loopus_port.py.bak.20261206`）。
- 启动 OK：`[LoopUS] merged 100 BF16 core LoRA deltas`。

**实测（/opt/models/qwen4-int8-loop2-d8）**

| 指标 | 基线 loop2 | d8（稠密 INT8） |
|---|---|---|
| KV tokens | 699,520 | **754,304 (+54,784)** |
| prefill 4K | 4,410 | 4,762 |
| prefill 8K | 9,195 | **7,524（-18%）** |
| decode 单流 | 75.2（ctx 2610） | 78.6（ctx 2615，同口径基线 78.4–78.6）|
| C4 / C16 | 154.9 / 265.4 | 155.7 / 262.2 |
| 显存 | 80,412 | 81,286 MiB |
| anon / oom_kill | 4.85 GB / 0 | 4.88 GB / 0 |

**关键负结论**：字节砍掉 40%（7.58→约 5.6 GB/step），decode 时间**一点没变**（13.3 ms→12.7 ms 内）。
profile 对比（pE1 vs pD1）：`fused_moe_kernel` 仍 15.87 ms、`_hc_mix` 3.78 ms、`_hc_combine` 2.92 ms、
bf16 GEMM 减少但被新的 int8 cutlass kernel + `_per_token_quant_int8`（1008 次 × 2.5 µs）部分抵消。
→ **decode 的瓶颈不是这 2 GB 权重**，是固定延迟/占用（下一步查 host sync 与图回放，不是继续砍字节）。

### 5.12 KV 上 FP4？——**不是 FP4 训练，A100 也没有 FP4 路径**

- `config.json` 里 `fp4/float4/e2m1/mxfp4` 出现次数 = **0**；PLE 是 F8_E4M3、路由专家是 INT8 W8A8、
  稠密现已 INT8。→ 模型不是 fp4 训练/发布。
- SGLang 1.0 的 nvfp4 KV 代码全部被平台门控：`model_config.py:511/523` 用
  `get_platform().is_sm100`。**SM80（A100）不进这条路径**，`--kv-cache-dtype` 实际只有
  auto / fp8_e4m3 / fp8_e5m2 可用（现网即 e5m2）。
- 因此 FP4 KV 在 A100 上只能"存 fp4、用时反量化"，省的是显存（14 KiB/token→7 KiB/token），
  不是带宽；1M KV 会从 14.0 GiB 降到 7.0 GiB，但需自写反量化 kernel，质量风险高。
- 1M 缺口硬账：现 754,304 × 14 KiB = 10.07 GiB，到 1,048,576 需 14.0 GiB → **还差 3.93 GiB**。
  稳妥路径仍是 `--mamba-ssm-dtype bfloat16`（42 层 × 43 MiB ≈ 省 1.77 GiB）+ 压
  `--max-running-requests`/`--max-mamba-cache-size` + 抬 `--mem-fraction-static`。

## 4. 已证伪 / 不要重测（继承 + 本会话新增）
- 继承：spec2/4/8；fp16 KV；`--prefill 16384/32768/auto`；`--ple-io mmap`；`--ple-inflight 1024`；`--vram-reserve-mib 8192`；`--expert-cache 8192`；`--kv-grow`；2M 上下文；16×1M。
- 新增：pod 无 `ninja` 会导致 EAGLE 的 `kernels/ops/speculative/tree.py` JIT 失败（`FileNotFoundError: ninja`）→ 已 `pip install ninja` 修复。

## 5. 确定性攻坚日志（2026-12-07）

### 5.1 #51395 修法在 K=2 上跨冷启动 **失败**（16:15 UTC）

配置：`SGLANG_DSA_FUSE_TOPK=false` + `--dsa-topk-backend torch`，spec 关，其余同基线。
方法：两次冷启动各跑同一 prompt（455 / 1797 token）48 步，temperature=0，`return_logprob, logprob_start_len=-1`，
比对 (token_id, logprob)。脚本 `/opt/sglang_a100/det_dump.py` + `det_cmp.py`。

| prompt | ids_equal | max\|Δlogp\| | 首次分歧 |
|---|---|---|---|
| 455 tok | True | 0.0728 | 第 1 步 |
| 1797 tok | False | 2.2069 | 第 1 步 |

结论：**官方修法对 Qwen4 的 QSA 路径无效**。且分歧出现在第 1 步、短上下文 topk 近似全选，
说明 topk 顺序不是本机主因。

同配置性能（对比基线）：prefill 4K 7,500（-18%）、8K 8,548（-7%）；decode 单流 75.2 不变；
C4 151.9、C16 264.1；显存 80,504 MiB、306 W、1410 MHz、anon 4.88 GB、oom_kill 0。

### 5.2 下一个假设：FlashInfer autotune 跨进程选不同 tactic

`disable_flashinfer_autotune` 默认 False；每个新进程按计时挑 tactic，同进程稳定、跨进程漂移——
与"同进程 5/5 一致、跨冷启动必崩"完全吻合。
实验（进行中）：只加 `--disable-flashinfer-autotune`，两次冷启动比对（tag k2det2a/2b）。

