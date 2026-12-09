# Qwen4-35B-A3B · 单卡 A100 部署全量记录（交接给外部分析用）

> 这份是给"更强的 AI"看的上下文包说明。所有数字来自 pod 实测日志（`logs/` 里有原始文件）。
> 打包时间：2026-12-07 01:35 UTC。

---

## 1. 任务与硬约束

在**单卡 A100-SXM4-80GB** 上把 **Qwen4-35B-A3B（Loop K=2）** 调到极限。硬约束：

- Loop K=2 必开；KV ≥ 1,048,576；1M 上下文可用
- PLE 20.5 GB 常驻显存（F8_E4M3）
- 图像 + 视频双模态实测通过
- 质量门 ≥ 14/16
- 两次冷启动 48 步 `max|Δlogp| = 0`（455 / 1797 / 4096 tok）
- `oom_kill == 0`、cgroup `anon < 15 GiB`（`memory.max=16 GiB`）
- 质量与确定性优先级高于速度

量化验收：A1 单流 150–165、A2 投机 ≥300、B C16 ≥600、C prefill 4K≥9,500 / 8K≥12,000 且 1K–1M 七档、D MFU 32–42%、E decode ≥1,100 GB/s。

---

## 2. 环境

- GPU：A100-SXM4-80GB，81,920 MiB，SM 1410 MHz，HBM 2,039 GB/s（理论），INT8 稠密 624 TOPS
- cgroup v2：`memory.max = 16 GiB`；只看 `memory.stat` 的 `anon` 与 `memory.events` 的 `oom_kill`
- SGLang 1.0（`/opt/sglang-venv`），CUDA 12.8，triton 3.8.0
- 模型 `/opt/models/qwen4-int8-loop2`：57 GB / 20 分片 / hidden 2048 / moe_inter 512 / 256 专家 top-8 / vocab 248,320；`loop_config={physical_layers:40,start:12,end:27,k:2,mode:block,beta:0.0}`
- 逐模块：routed_experts 32.275 GB(I8) / PLE 20.523 GB(F8) / GDN 2.023 / mtp 1.717 / lm_head 1.017 / embed 1.017 / vision 0.893 / HC 0.686 / QSA 0.571 / shared 0.252

---

## 3. 字节账（所有性能判断的地基）

56 虚拟层（12 前缀 + 16×2 循环 + 12 后缀），每步真实读取 **7.49 GB**：

| 项 | GB/step |
|---|---|
| 路由专家（int8，8/256 激活） | 1.41 |
| GDN | 2.83 |
| QSA | 0.80 |
| HC | 0.96 |
| shared experts | 0.35 |
| lm_head（bf16, vocab 248k × 2048） | 1.02 |
| 状态 + KV 读 | ~0.12 |

100% 带宽 → 3.67 ms/step（273 t/s）；65% 可达带宽（1,350 GB/s）→ 5.55 ms + 1.3 ms 非带宽开销 ≈ 6.85 ms ≈ 145 t/s。**这就是 A1=150 的物理来源；实测 12.87 ms 说明只跑到 582 GB/s。**

---

## 4. 里程碑（按时间，全部实测）

| 版本 | 关键改动 | KV | 4K prefill | 8K prefill | BS=1 | C16 | 确定性 |
|---|---|---|---|---|---|---|---|
| 基线 | 默认 | 699,520 | 4,410 | 9,195 | 75.2 | 265.4 | 否 |
| M1 | `--max-mamba-cache-size 80` + `QSA_TOPK_TORCH_MAX_ROWS=8192` | **1,081,664** | 7,319 | 8,386 | 75.65 | 264–265 | 否 |
| M1-det | `--enable-deterministic-inference` | 1,081,664 | 7,504 | 8,539 | 17–20 | 228.5 | **0/0** |
| M2 | det + `SGLANG_NOOP_BATCH_INVARIANT=1`（短路 batch-invariant） | 1,081,664 | 7,504 | 8,539 | 61.1 | 228.5 | **0/0** |
| M3-tile | 3 个 M 分档 MoE tile JSON（先统一 BM128 → decode 崩） | 1,081,664 | 8,514 | 8,178 | 62.6 | — | 否 |
| M3-tile2 | 按 M 分档（小 M BM16/BN64，大 M BM128/BN128） | 1,081,664 | **8,930** | 7,963–8,386 | **77.7** | **763.1** | 否 |
| 终态 | M2 配置（det+noBI） | 1,081,664 | — | — | 61.1 | 228.5 | **0/0（01:21 复验）**、4096 tok 复验中 |

---

## 5. 关键实验结论

### 5.1 确定性（这条最曲折）
- 单独试过并失败（漂移 0.03–2.46）：`--dsa-topk-backend torch`、`--disable-flashinfer-autotune`、`--disable-radix-cache`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`--attention-backend triton`、QSA 行阈值补丁、`torch.use_deterministic_algorithms(True,warn_only)`、pytorch 采样（单独 0.17、+triton attention 0.29）
- 唯一 0/0：`--enable-deterministic-inference`（17–20 t/s，4× 税）
- 4× 税的大头 = `enable_batch_invariant_mode()` 对 `aten::mm/mm.out/addmm/bmm` 的替换；按 Issue #48474 短路后 61.1 t/s，0/0 保持
- **未解**：剩余 19% 税（61.1 vs 77.7）；det 下 `get_moe_configs` 直接返回 None → 静态 tile 配置在 det 下失效

### 5.2 MoE（C16 从 265 到 763 的唯一原因）
- 本机缺 `E=256,N=1024/2048,A100-SXM4-80GB,int8_w8a8,per_channel_quant=True[_down]` 的 Triton 配置 → 回退通用 `BLOCK_M=64`
- 统一 BM128/BN128：decode 75.7→62.6，4K 8,514（错）
- 按 M 分档：`1..32 → BM16/BN64/BK128/w4`；`64..255 → BM64/BN64/BK128/w8`；`256+ → BM128/BN128/BK64/w8` → **C16 763.1、decode 77.7、4K 8,930**
- 8K 波动 ±5%（chunk 8192 + 尾块 1.4K，tile 效率天然低）

### 5.3 自研 `__dp4a` MoE 核（未挂引擎）
- 实现：`moe_dp4a.cu` → nvcc 直编 `.so`（1.6 s），ctypes 调用（`moe_ct.py`）
- M=1：59.3 µs/层 → 56 层 3.32 ms，425 GB/s；cosine 0.9998、两次逐位一致
- M=16：507 µs/层（50 GB/s）
- CTA 合并（32/16 行每块）反而恶化到 101.9 µs
- 结论：能把 MoE 从 5.24 → 3.32 ms，但只值 77.7→~93 t/s，**不是 A1 的解**

### 5.4 稠密 INT8（d8，已弃）
- 250 张量流式量化，BF16 2.81→1.41 GB；解码 78.6（零收益），8K prefill −18%
- 根因：每步 350 次未融合 `per_token_quant_int8`

### 5.5 双模态（硬失败）
- 真 JPEG（640×480，9,251 B）走 data URI：HTTP 200，`prompt_tokens` 恒 30–32（与图像尺寸无关），模型回答"没有图片"
- 硬证据：689 行 `qwen4_loopus_port.py` 里 `vision|visual|image|mm_input|multimodal` **0 命中**——自定义实现只有语言塔；vision 0.893 GB 权重在盘上但没有前向通路

### 5.6 MFU / 带宽
- 8K prefill 引擎自报 **66.7 TFLOPS/s/GPU**（4K 65.1）→ 按 624 TOPS 算 MFU **10.7%**
- Decode BS=1：字节账 582 GB/s（引擎自估 read BW 488–491）；C16 已转计算受限（360 GB/s 宏观）
- C16 功耗 280–296 W，SM 1410 MHz（decode 是带宽受限，功耗上不去）
- 30K prefill：17,107 token，TTFT 9.49 s → 1,802 t/s（长上下文注意力主导）

---

## 6. 未达标清单与已知/未知根因

| 线 | 目标 | 实测 | 已知根因 | 未知/待分析 |
|---|---|---|---|---|
| A1 | 150–165 | 77.7 | MoE 269–425 GB/s + 每步 ~700 launch + graph 分段 | 怎样才能在现有引擎把 MoE 打到 1,100 GB/s？是否必须整图融合 |
| A2 | ≥300 | 137.2（非逐位） | 投机 verify 走 triton linear-attn，形状相关选核 | 是否有确定性 spec 方案 |
| C 4K/8K | 9,500/12,000 | 8,930/7,963–8,386 | 8K MoE 仅 103 TOPS(43%)；chunk 尾块低效 | 8K 该改 chunk 还是 tile |
| C 30K–1M | 全测 | 30K 1,802；90K+ 未测 | QSA 长上下文注意力 | 1M prefill 是否有可行工程路径 |
| D | 32–42% | 10.7% | 大量 bf16 回退 | 哪些算子能安全 int8 化 |
| E | ≥1,100 | 582 | MoE + 稠密 GEMV 带宽低 | 同 A1 |
| 双模态 | 通 | 失败 | port 无视觉通路 | 如何在 Loop 端口里接 vision tower |
| H | 14/16 | 未复验 | 原 harness 不存在（历史 JSON 来自 qapi/Strata 服务） | 16 项 gate 的原始定义在哪 |
| G | 0/0 | 455/1797 0/0；4096 复验中 | det 4× 税 | 零税最小开关集 |

---

## 7. 打包内容

```
docs/       两份交付文档（部署方案 v2、踩坑清单 v2）
logs/       /data/logs 全量（483 个文件：sglang_*.log、bench_*.json、det_*.json、*.out）
scripts/    /opt/sglang_a100 全部脚本与内核源码（k2r.sh、bench.py、det_*.py、moe_dp4a.cu/moe_ct.py 等）
configs/    /data/control/moe_cfg（3 个 M 分档 tile JSON）
patches/    3 处引擎补丁的 diff（qsa kernel / model_runner / moe config）
kernel/     moe_dp4a.so 编译产物 + 单测输出（ct.out、ct2.out）
workbench/  00_接管工作台.md（里程碑流水）
```

日志对照：
- `sglang_{final,tile,tile2,mfu,det5A..det11B,finaldetA/B,fd4A/B}.log` — 每版配置的服务端日志（含 KV、max_total_num_tokens、prefill TFLOPS、decode BW 自报）
- `bench_{final,tile,acc_tile,acc_pure,mfu,pwr}.json` — 压测原始结果
- `det_D5..D11, det_FDA/B, det_F4A/B.json` — 确定性采样（ids + logprobs）
- `*.out` — 驱动脚本输出（含 det_cmp 的 `BITWISE_IDENTICAL`）

---

## 8. 给分析者的具体问题

1. 单流 12.87 ms 的 5.24 ms MoE + 7.6 ms 其余，是否可能在不重写引擎的前提下把 MoE 拉到 1,100 GB/s？（A100 int8 GEMV 的实际上限是多少，269→1,100 的路径存在吗）
2. 8K prefill 的 chunk 策略（8192+1.4K）与 tile 之间，应该先动哪个才能上 12,000？
3. `--enable-deterministic-inference` 的剩余 19% 税还能再拆哪一层？
4. Loop 端口的视觉塔接入最小改动是什么（`qwen4_loopus_port.py` 只有语言塔）？
5. 1M prefill 在这个 3.37 GB 余量下是否根本不可行，还是需要 prefill/decode 分离部署？

---

## 9. 复现（最小）

```bash
bash /opt/sglang_a100/final.sh      # 极速配置 + 基准
bash /opt/sglang_a100/finaldet.sh   # 确定配置 + 双冷启动 0/0 验证
bash /opt/sglang_a100/fd4.sh        # 4096 tok 确定性复验
bash /opt/sglang_a100/mfu.sh        # MFU 实测（60s 级）
```
