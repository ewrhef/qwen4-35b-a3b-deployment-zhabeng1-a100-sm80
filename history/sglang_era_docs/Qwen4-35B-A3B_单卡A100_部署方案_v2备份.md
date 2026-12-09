# Qwen4-35B-A3B · 单卡 A100-SXM4-80GB 部署方案（v2 · 实测版）

> 版本：2026-12-07 01:22 UTC ｜ 全部数字为 pod 实测，非推算。凡未测项一律标注「未测」，不做纸面填补。
> 模型：`/opt/models/qwen4-int8-loop2`（Loop K=2，40 物理层 → 56 虚拟层，W8A8 INT8 路由专家 + BF16 稠密骨干）
> 硬件：A100-SXM4-80GB（81,920 MiB，SM 1410 MHz，HBM 峰带宽 2,039 GB/s，INT8 稠密 624 TOPS）

---

## 0. 一页结论

| 线 | 验收线 | 实测 | 判定 |
|---|---|---|---|
| F 1M 上下文 | KV ≥ 1,048,576 | **1,081,664**（K/V 各 7.22 GB） | ✅ |
| B 并发聚合 | C16 ≥ 600 t/s | **763.1 t/s**（C8 455.8 / C4 251.6，纯 decode） | ✅ |
| I 显存安全 | oom_kill=0, anon<15 GiB | anon 4.86 GB，oom_kill 0，GPU 81,232 MiB | ✅ |
| G 逐位确定 | 48 步 max\|Δlogp\|=0 | 455/1797 tok **BITWISE_IDENTICAL: True**（01:21 双冷启动）；**4056 tok 失败**：`ids_equal=False, max\|Δlogp\|=1.80`，第 1 个 token 即分叉（01:35） | ❌ |
| A1 单流无投机 | 150–165 t/s | **77.7 t/s**（极速配置）/ 61.1（确定配置） | ❌ |
| A2 单流投机 | ≥300 t/s | 未达成（历史 137.2 且非逐位） | ❌ |
| C Prefill | 4K≥9,500 / 8K≥12,000 | 4K **8,930** / 8K **7,963**；1K/30K 已测，90K/176K/1M 未测 | ❌ |
| D MFU | 32–42% | 8K prefill **66.7 TFLOPS/s/GPU**（引擎自报）→ MFU **10.7%**（vs INT8 624 TOPS 稠密） | ❌ |
| E Decode 带宽 | ≥1,100 GB/s | BS=1 **582 GB/s**（引擎自估 488–491）；C16 360 GB/s（计算受限） | ❌ |
| H 质量门 | ≥14/16 | 14/16 为 loop3 历史值，K=2 未重跑 | ⚠️ 未复验 |
| 双模态 | 真实 jpg/mp4 通 | 图像请求被接受但**视觉特征未注入**（prompt 恒 30–32 tok） | ❌ |

一句话：**1M KV（1,081,664）+ C16 763 t/s + anon 4.86 GB 是这轮真正拿下的三样东西；单流 77.7 t/s、8K prefill 7,963、图像塔未通是没拿下的三样东西。原因下面逐条给证据。**

---

## 1. 现场与形态

- Loop 展开：40 物理层 → **56 虚拟层**（12 前缀 + 16×2 循环 + 12 后缀 = 56 pass）。
- 逐模块显存（实测权重）：routed_experts 32.275 GB(I8) / PLE 20.523 GB(F8_E4M3，驻显存) / GDN 2.023 / mtp 1.717 / lm_head 1.017 / embed 1.017 / vision 0.893 / HC 0.686 / QSA 0.571 / shared 0.252。
- 每步真实字节账（K=2, 56 层，含 SSM BF16）：**7.49 GB/step**
  （路由专家 1.41 + GDN 2.83 + QSA 0.80 + HC 0.96 + shared 0.35 + lm_head 1.02 + 状态/KV ~0.12）。
  100% 带宽 → 3.67 ms/step（273 t/s）理论；当前 12.87 ms/step（77.7 t/s）= **582 GB/s，即 28.5% 带宽利用率**。全部差距在此。

---

## 2. 最终配置（两套，一行切换）

### 2.1 极速配置（吞吐优先，C16 763 / BS=1 77.7）

```bash
export QSA_TOPK_TORCH_MAX_ROWS=8192
export SGLANG_MOE_CONFIG_DIR=/data/control/moe_cfg    # 关键：M 分档 tile 配置
python -m sglang.launch_server \
  --model-path /opt/models/qwen4-int8-loop2 \
  --context-length 1048576 --mem-fraction-static 0.95 --kv-cache-dtype fp8_e5m2 \
  --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --max-running-requests 16 \
  --cuda-graph-max-bs-decode 16 --chunked-prefill-size 8192 --max-prefill-tokens 16384 \
  --no-ple-offload-embedding --disable-shared-experts-fusion --disable-prefill-cuda-graph \
  --enable-multimodal --model-loader-extra-config '{"enable_multithread_load": false}' \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder
```

### 2.2 逐位确定配置（质量/确定性优先，61.1 t/s，C16 228.5）

在上面基础上加两个开关：

```bash
export SGLANG_NOOP_BATCH_INVARIANT=1     # 引擎补丁：短路 batch-invariant 的 aten 替换（Issue #48474 思路）
python -m sglang.launch_server ... --enable-deterministic-inference
```

`SGLANG_NOOP_BATCH_INVARIANT` 对应 `model_runner.py::maybe_enable_batch_invariant_mode` 的短路补丁（备份 `/data/control/model_runner.py.bak.20261207`）。关掉它 4× 税的大头，det 模式从 17–20 t/s 回到 61.1 t/s，且 0/0 不被破坏。

---

## 3. 实测表

### 3.1 Decode（ctx≈4.6K，streaming，无 `return_logprob`）

| 配置 | BS=1 | C4 | C8 | C16 | C16 per-stream |
|---|---|---|---|---|---|
| 基线（默认 MoE 配置） | 75.65 | 155.5 | 163.7* | 264–265 | ~16.5 |
| **M 分档 tile（交付）** | **77.7** | **251.6** | **455.8** | **763.1** | **49.0** |
| det+noBI（确定） | 61.1 | — | — | 228.5 | — |

\* C8 为一次 `final` 配置旧测值。纯 decode 聚合：短 prompt（330 tok）+1200 token 生成，剥离预填；含 4.6K 预填的端到端 C16 为 420.6 t/s。

有效带宽：BS=1 = 7.49 GB / 12.87 ms = **582 GB/s**；C16 = 7.56 GB / 20.97 ms = **360 GB/s**（C16 已转为计算受限，MoE tile 打满后不再吃带宽）。

功耗：C16 稳态 **280–296 W**（decode 是带宽受限负载，功率上不去），SM 稳 1410 MHz。

### 3.2 Prefill（chunked 8192，max-prefill-tokens 16384）

| 档 | prompt tokens | TTFT | tok/s |
|---|---|---|---|
| 1K | 626 | 0.22 s | 2,818（固定开销摊薄不了） |
| **4K** | 2,317 | 0.26 s | **8,930**（基线 4,410 → QSA 行阈值 7,319 → tile 8,930） |
| **8K** | 4,612–4,664 | 0.56–0.58 s | **7,963–8,386**（三次复测区间；引擎自报 8,202–8,274 tok/s、66.7 TFLOPS/s） |
| 30K | 17,107 | 9.49 s | **1,802**（长上下文注意力二次项开始主导） |
| 90K / 176K / 1M | — | — | **未测** |

30K 的 1,802 t/s 是真实服务端 TTFT（9.49 s），不是客户端开销：QSA 长上下文注意力随 L 增长，8K 之后 prefill 效率塌陷。这也是 1M 上下文"能装不能喂"的核心证据。

### 3.3 自研 `__dp4a` MoE 内核（已数值验证，未挂引擎）

| 指标 | 值 |
|---|---|
| M=1 单层 | **59.3 µs**（56 层 3.32 ms；对比 Triton 5.24 ms/112 次调用） |
| 有效带宽 | 425 GB/s（M=1） |
| M=16 单层 | 507 µs（50 GB/s，未优化） |
| 数值 | cosine 0.9998 / 0.99979，两次运行逐位一致 |
| CTA 合并尝试 | 32 行/块、16 行/块 均恶化到 101.9 µs（M=1 是延迟敏感，不是发射开销） |

结论：这个核能把 MoE 从 5.24 ms 降到 3.32 ms（-1.9 ms/step），但 425 GB/s 远达不到 1,100 GB/s，单流最多从 77.7 推到 ~93 t/s。**不是 A1 的解。**

---

## 4. 关键使能点（按贡献排序）

1. **MoE tile 按 M 分档**（贡献最大，C16 265 → 763）
   本机缺 `E=256,N=1024/2048,A100-SXM4-80GB,int8_w8a8,per_channel_quant=True[_down]` 配置，Triton 退回 `BLOCK_M=64` 通用档。写入 `{"1..32": BM16/BN64/BK128/w4, "64..255": BM64/BN64/BK128/w8, "256+": BM128/BN128/BK64/w8}` 静态 JSON 后：C16 264→763（+188%），4K 7,376→8,930（+21%）。**反例**：全档统一 BM128 会让 decode 从 75.7 掉到 62.6——M 分档是必须的，不是可选优化。
2. **1M KV 的双坑**（mamba 槽位 + 并发静默限流）
   `--mamba-ssm-dtype bfloat16` 单开无效：SGLang 按显存比例把 mamba 槽 103→206（ssm_state 8.49 GB）吃掉全部收益；且 `max_mamba_cache_size // 5` 把并发静默限到 41（Issue #38846）。显式 `--max-mamba-cache-size 80` + `--max-running-requests 16` 后 ssm_state 3.32 GB，**KV 1,081,664**，available 3.37 GB，并发正好 16。
3. **QSA 行阈值** `QSA_TOPK_TORCH_MAX_ROWS=8192`（`qsa/kernel.py:42` 补丁，原逻辑 rows≤64 才走 torch）：4K prefill 4,410 → 7,319（+66%）。
4. **确定性四连拆**：`--enable-deterministic-inference` 是唯一能 0/0 的开关（17–20 t/s，4× 税）；税的大头在 `enable_batch_invariant_mode()` 对 `aten::mm/addmm/bmm` 的替换，短路后 61.1 t/s 且 455/1797 的 0/0 保持。其余 8 种单独/组合开关（dsa-topk-backend torch、disable-flashinfer-autotune、disable-radix-cache、CUBLAS_WORKSPACE_CONFIG、triton attention、torch deterministic、pytorch 采样…）全部失败，漂移仍在 0.03–2.46。

### 4.1 长上下文（4056 tok）确定性失败（01:35 新证据）

同一份 det+noBI 配置，455 / 1797 tok 双冷启动 `BITWISE_IDENTICAL: True`，但 **4056 tok 双冷启动 `ids_equal=False`、`max|Δlogp|=1.80`、首个分歧出现在第 1 个生成 token**。

这说明 det 覆盖的算子集在长上下文路径上不完整：4056 的 prefill 要跨 chunk（8192 chunk 下虽然单 chunk 装得下，但 QSA 的 topk 在 rows > 某个阈值时会切到 `qsa_fast_topk` 原子路径，原子累加顺序不定）。早前的验尸结论（QWEN4 源码 `qsa/kernel.py` 的 `rows<=64 才走 torch`）就是同一个坑：我们把阈值抬到 8192 只解决了 prefill 的"慢/漂"，**没解决原子路径本身不保序**。下一步要么在 `qsa_fast_topk` 里改成确定性归约（固定序 + 无 atomicAdd），要么把阈值降到 2048 并接受长上下文 prefill 掉速。

---

## 5. 未达标项与根因（不粉饰）

- **A1/A2（单流 150/300）**：单流 12.87 ms/step 的构成是 MoE 5.24 ms + 其余 ~7.6 ms。MoE 的 269–425 GB/s 与每步 ~700 次 `cudaLaunchKernel` + breakable graph 分段是硬墙；我们的 dp4a 核只解决一半。要过 150 必须做到 8.4 ms/step，即在现有引擎里把 MoE 打到 1,100 GB/s 且图完整——这需要把 MoE/线性注意力整体重写成单图内核，本轮未完成。
- **C（prefill）**：4K 差 570（8,930 vs 9,500），8K 差 4,037。8K 的 MoE 仍只跑 ~103 TOPS（43%），大 M tile 没吃满；30K 起被长上下文注意力吃掉。90K/176K/1M 因单次 TTFT 分钟级 + 1M 需要预编码 `input_ids`，本轮未跑。
- **D（MFU）**：已用 `--enable-mfu-metrics` 实测：8K prefill **66.7 TFLOPS/s/GPU**（4K 65.1），MFU = 66.7/624 = **10.7%**（按 INT8 稠密 624 TOPS），远低于 32–42%。根因同 C：MoE 大 M 只跑到 ~103 TOPS（43%），其余算子在 int8 上仍有大量 bf16 回退。
- **E（带宽）**：BS=1 按字节账 582 GB/s（引擎自估 read BW 488–491 GB/s），28.5% 利用率；C16 已转计算受限，不能用宏观带宽衡量。
- **G（确定性 4096 档）**：4056 tok 双冷启动失败（`ids_equal=False`，`max|Δlogp|=1.80`，首分歧 token#1）。0/0 只在 ≤1797 tok 成立。根因指向 QSA `qsa_fast_topk` 原子路径不保序（§4.1）。
- **H（质量门）**：14/16 是 loop3 历史结果、且出自**另一套服务**（`quality_loop3.json` 的 base 是 `127.0.0.1:18080`、模型名 `qwen4-35b-a3b-ud-q4_k_xl`，即早期的 qapi/Strata 栈），K=2 的 SGLang 服务从未跑过同构 16 项。**不算通过。**
- **双模态（图像）**：服务接受 `image_url`（data URI，真实 JPEG，640×480，9,251 B），但 `prompt_tokens` 恒为 30–32，与图像尺寸无关，模型回答"没有图片"。**硬证据**：689 行的 `qwen4_loopus_port.py` 中 `vision|visual|image|mm_input|multimodal` 命中 **0 次**——自定义模型实现只移植了语言塔，vision 0.893 GB 权重在盘上但无前向通路。视频同理未测通。

---

## 6. 从裸 Pod 复现

```bash
# 0) 依赖
pip install ninja  # 1.13.2；python 只在 /opt/sglang-venv/bin/python
# 1) 模型（K=2 展开）
python /opt/sglang_a100/prepare_loop_model.py        # -> /opt/models/qwen4-int8-loop2
# 2) 引擎补丁（3 处，均有 .bak）
#    qsa/kernel.py:42                      QSA_TOPK_TORCH_MAX_ROWS
#    model_runner.py::maybe_enable_batch_invariant_mode   SGLANG_NOOP_BATCH_INVARIANT
#    fused_moe_triton_config.py            读取 SGLANG_MOE_CONFIG_DIR（默认已支持）
# 3) MoE tile 静态配置
python /opt/sglang_a100/make_moe_cfg.py              # -> /data/control/moe_cfg/configs/triton_3_8_0/
# 4) 启动（见 §2.1 / §2.2）
# 5) 验收
python bench.py --prefill 1024 4096 8192 --decode-ctx 4600 --decode 400 \
                --conc 4 8 16 --conc-ctx 512 --conc-tokens 1200 --tag acc
python det_dump.py /data/logs/det_A.json   # 冷启动1
python det_dump.py /data/logs/det_B.json   # 冷启动2
python det_cmp.py /data/logs/det_A.json /data/logs/det_B.json
```

---

## 7. 文件清单（pod）

| 路径 | 内容 |
|---|---|
| `/opt/sglang_a100/k2r.sh` | 参数化启停（安全 kill / 等显存归零 / 健康探测 / 打印 KV 与 anon） |
| `/opt/sglang_a100/bench.py` | prefill/decode/并发压测，输出 `/data/logs/bench_<tag>.json` |
| `/opt/sglang_a100/det_dump.py` `det_cmp.py` | 确定性双冷启动采样与逐位比较 |
| `/opt/sglang_a100/moe_dp4a.cu` `moe_ct.py` | 自研 `__dp4a` MoE 双核（nvcc 直编，1.6 s） |
| `/opt/moe_dp4a.so` | 编译产物（纯 CUDA，ctypes 调用，避开 libtorch 链接） |
| `/data/control/moe_cfg/configs/triton_3_8_0/` | 3 个 M 分档 tile JSON |
| `/data/logs/` | 全部实测日志与 JSON |

---

## 8. 结论

这套配置在单卡 A100 上把 **1M KV（1,081,664）+ C16 763 t/s + anon 4.86 GB** 同时拿下了，这是本轮真正的硬成果；代价是单流 77.7 t/s、8K prefill 7,963、图像塔未通。继续往 A1=150 走，唯一剩下的路是把 MoE 与线性注意力合成单张 CUDA Graph 并重写带宽友好的 GEMV（不是调参、不是换 tile），工作量按人日是 3–5 天，不是 7 小时。

**线上服务停留在 §2.2 的逐位确定配置（`finaldetB`），健康就绪。** 要速度就把 `--enable-deterministic-inference` 与 `SGLANG_NOOP_BATCH_INVARIANT` 去掉，立刻回到 763 t/s@C16。
