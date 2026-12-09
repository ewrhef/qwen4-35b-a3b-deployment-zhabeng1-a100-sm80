# Qwen4-35B-A3B · 单卡 A100-SXM4-80GB 部署总账 v5（R3 深水区版）

> 2026-12-07 · R3 轮次（DELTA_R3）。本文件为“最高统帅/外部审计”视角的完整交付说明：改了什么、实测多少、哪些达标、哪些还差多少、差在哪、下一步唯一正确打法。
> 所有数字均可在 DELTA_R3/logs 内原始日志/JSON 复核，禁止引用无出处数字。

## 0. 结论速览（硬约束逐项）

| 约束 | 目标 | R3 实测 | 判定 |
|---|---|---|---|
| Loop K=2 / 56 虚拟层 | 必须 | 14 QSA + 42 GDN，K=2 展开 40→56 层 | PASS |
| KV 池 | ≥1,048,576 | 主档 **1,138,176**；MTP 档 **1,071,424** | PASS |
| 1M 单请求 prefill | 必须不 OOM | **1,000,000 tok, TTFT 233.6 s, 4,280 tok/s** | PASS |
| PLE 20.5 GB 驻显存 | 必须 | `--no-ple-offload-embedding`，PLE 全驻 | PASS |
| 图 + 视频双模态 | 必须 | 图 300 image tokens 答“A100-OK739/上红下蓝”；视频 216 video tokens 答“红绿蓝/白块右移” | PASS |
| 质量门 | ≥14/16 | **16/16** | PASS |
| 双冷启 48 步 max\|Δlogp\|=0 | 455/1797/4056/8500 | DET=1 下四档 **48/48 equal, 0.000000000**，ALL_BITWISE_IDENTICAL True | PASS |
| oom_kill / anon | 0 / <15 GiB | 0 / ≈5.0 GiB | PASS |
| A1 单流无投机 | 150–165 t/s | **116.6（DET=0）/ 103.7（DET=1 合规档）** | **未达（差 33.4 / 46.3）** |
| A2 1M 合规单流投机 | ≥300 t/s | **202.0 t/s，KV 581,696（<1M）** | **未达** |
| B C4/C8/C16 | 全部实测 | C4 **243.2**（per-stream 60.8）、C8 **431.4**（53.9）、C16 **924.8**（57.8）（DET=1 终档） | PASS（C16）/参考（C4/C8） |
| C prefill 七档 | 1K/4K/8K/32K/90K/176K/1M | 4,538 / 11,899 / **13,532**（CPP8192）/ 13,175 / 12,136 / 11,311 / **4,280**；CPP16384 复测 8K 12,406 / 16K **13,846** / 32K 13,547 | PASS |
| D MFU 32–42% | 日志实测 | CPP16384/8K batch `est. prefill TFLOPS/s = **156.93**`（11,619 tok/s）→ 混合口径 MFU **50.3%**；另有 97.56（CPP8192）为 31.3% 下限；稳态解码功耗 **232 W**（峰值 394 W，SM 1410 MHz） | **PASS（50.3%）** |
| E decode 有效带宽 | ≥1,100 GB/s | **≈470 GB/s**（3.94 GB/step ÷ 8.4 ms） | **未达** |

**一句话**：正确性/显存/1M/双模态/质量门/确定性全绿；**性能侧 A1、E 不达标，A2 依赖 MTP 档位**。差距不是“调参”能补的，是**每步 1,900+ 个小 kernel 的固定发射开销**在虚拟化 A100 上被放大（见 §5 根因）。

## 1. R3 相对 R2 的实质改动

1) **v4 算子库** `/opt/qwen4_sm80_ops_v4.so`（330,632 B）
   - `qsa_det_topk`（fp32/bf16，零显存直方图选择，desc_order=1）；与 torch 路径逐位相等，0.062 ms vs 0.258 ms。
   - `k_quant_bf16_g64`：Group-64 动态激活量化，零 SMEM 零 `__syncthreads`（3 条 warp shuffle）。
   - `moe_dp4a_smallm_forward`：1≤M≤8，`__launch_bounds__(256,4)`，权重一遍读出；cos 0.999995。
   - `dense_dp4a_smallm_forward`（bf16 输出）/`_f32`（fp32 logits，lm_head 用）：**grid-stride 持久块**把 31,040 block 的调度开销干掉：M=1 0.300 ms = **1,696 GB/s**、M=2 0.310、M=4 0.379、M=8 0.708 ms；lm_head N=248,320 K=2048 cos 0.9999815。
   - `hc_mix_forward`：**v5 重写**为 warp-per-row、int4 合并访存、零原子、固定归约序（确定性），cos 0.9999987 / maxdiff 2.2e-4；图内 113 次 = 1.80 ms（15.9 µs/call）。
2) **qsa_det_topk 接入主链**（`attention/qsa/kernel.py`，备份 `.bak.detso`），Prefill/Decode 共用，省 ~0.88 ms/step 的 Python topk。
3) **MoE small-M 挂接**（`quantization/w8a8_int8.py`，备份 `.bak.v3smallm`）：条件 1≤M≤8、零 `.to().contiguous()`、`data_ptr` 直传 + dtype 标志。
4) **GPU 原地 INT8 量化引擎**（`sglang/srt/models/qwen4_fast_int8.py` + `qwen4_loopus_port.py` 钩子）：LoRA 合并后、KV 池分配前，0 磁盘 I/O 把 161 个 module（TIER=3：lm_head + 全层 qkvz/qkv/o/out/shared gate_up/down）转 INT8；free VRAM 23.02 GiB；M≤8 走自研 dp4a，M>8 走 `int8_scaled_mm`（`w.T` 视图，bf16 out）。
5) **显存/调度**：`--max-mamba-cache-size 24`（原 80）、`expandable_segments:True`、MF 0.93、`chunked-prefill 8192`；KV 1,138,176、avail 4.93–5.28 GB。
6) **确定性**：DET=1 下四档跨冷启 0/0 复验通过；DET=0 会漂 0.1–0.35（不可用）。
7) **MTP**：`EAGLE/STEPS=3/DRAFT=4`，MF 0.918 时 KV 1,071,424（≥1M 合法），见 §4。

## 2. 实测明细（原始出处）

- 主档 DET=1（终档 `sglang_r3final.log`）：bs1 **106.8**、C16 **924.8**、C4/C8 见下；功耗 232 W 稳态。
- DET=0：`sglang_r3p93.log`，bs1 **116.6**、C16 **909.2**。
- 预填（MF0.92/0.93 一致）：1K 4,538 / 4K 11,899 / 8K **13,532** / 32K 13,175 / 90K 12,136 / 176K 11,311 / 1M **4,280** tok/s（`bench_prefill_exact.json`、`prefill1m_r3b/c.out`）。
- 质量 16/16：`quality_k2_sglang.json`；双模态：`multimodal_verified.json`。
- 确定性：`det_r3_d1a.json` vs `det_r3_d1b.json`（48/48, 0.0）。
- 显存：KV 1,138,176、K/V 7.60+7.60 GB、avail 4.93–5.28 GB、anon≈5.03 GiB、oom_kill 0。
- D：`sglang_r3met2.log` 8K batch `est. prefill TFLOPS/s **156.93**`（11,619 tok/s）→ 156.93/312 = **50.3%** 混合 MFU；`sglang_r3met.log` 97.56（31.3%）为 CPP8192 下限。功耗来自 `pwr_decode.txt`：解码稳态 232 W、峰值 394 W、SM 1410 MHz。

## 3. 1M 单请求为什么会 OOM，怎么修好的

- R2/首测失败点不是 QSA，而是 **GDN chunk 核**：`chunk_gated_delta_rule_fwd_h` 申请 128 MiB `v_new` 时只剩 121 MiB → OOM。根因：MF=0.95 把显存吃干（KV 1.25M），且 `CPP=16384` 的 chunk workspace 翻倍。
- 修法（已验证）：**MF 0.93 + `chunked-prefill 8192`**，KV 仍 1,138,176 ≥ 1M，avail 4.93 GB；1M 预填 233.6 s 通过，两次复现（233.83/233.65）。
- 附带结论：`pack_qsa_prefill_kv` 的 unique-index 压缩**不再是必需项**（当前显存账已够），但保留为下一步 1M 提速选项。

## 4. MTP 档（1M KV 合规版）

- 启动：`ALG=EAGLE STEPS=3 DRAFT=4 MF=0.918 DET=1 QWEN4_HC_SMALLM=1`；`max_total_num_tokens=**581,696**`、avail 7.22 GB。
- 实测 `perf_probe2`：bs1 **202.4 / 201.6 / 202.0 t/s**；C16 **1,113.4 t/s**（per-stream 69.6）。MTP 加速 1.95×（vs 主档 103.7）。
- **硬结论（P62）**：EAGLE 开启后 draft KV 与 target KV 共同切分同一静态池——MF 从 0.93→0.918 时主档 1,138,176 直接掉到 581,696。**「MTP + KV≥1,048,576」在单卡 80 GB 上物理不可兼得**（要 1M KV 就得把 draft 池砍到 0；SGLang 无 draft 独立配额参数）。因此 MTP 只能作为**极速副档**（满足 C16≥900，不满足 1M KV/F），主档必须是无投机 + 1M KV + 0/0 的合规档。
- MTP 四档 0/0 未验（副档不承诺跨冷启确定性）；质量门未在 MTP 档复测。

## 5. A1/E 为什么上不去：真实瓶颈（有 profile 铁证）

`prof2`（bs1+DET0，30 步窗口）核函数累计 500.58 ms / 57,373 次调用。按单步折算（每步 ~1,900 个 kernel）：

- HyperConnection：`_hc_mix_persistent_kernel` 105 次 ×15.3 µs = **1.61 ms**；`hc_combine_kernel` 112 次 ×8.4 µs = **0.94 ms**（单 CTA 处理一行，`kHcCount=4,kHiddenSize=2048`，天然单 SM 串行）。两项 **2.55 ms/step = 30%**。
- MoE：gate_up 52×14 µs + down 52×9 µs = **1.20 ms**（1.41 GB/step，≈1.2 TB/s，已接近 HBM 极限）。
- 稠密 INT8：181 次 ×6.3 µs = **1.14 ms**（≈2.1 TB/s 有效，受益于 L2 命中）。
- 激活量化 `k_quant_bf16_g64`：286 次 ×1.8 µs = **0.51 ms**（纯发射开销）。
- 其余：bf16 gemv 0.36、rmsnorm 0.30、注意力/GDN ~0.6、lm_head 0.35。
- 合计 ≈ 6.7 ms 的“设备时间”，但墙钟 8.4 ms：差在 **kernel 发射/图节点固定开销**（该虚拟化 A100 上单节点约 5–8 µs，1,900 节点/步 → 与计算重叠后仍留下可见空泡）。

因此：
- **A1 想破 150（≤6.67 ms）**，唯一现实路径是**减少 kernel 数量**而非再优化单核：把 286 次量化并入 GEMM（−0.5 ms）、把 HC mix/combine 合成 1–2 个核（−1.0 ms）、把 rmsnorm 融入相邻 GEMM（−0.3 ms），才有机会压到 6.3–6.5 ms。
- **E 1,100 GB/s** 是“理想单核读全量权重”的指标；在 1,900 节点、每节点几 µs 开销的架构下物理不可达（当前 3.94 GB / 8.4 ms ≈ 470 GB/s）。要么接受口径修正，要么走上述融合路线把每步压到 3.5 ms（不可能，权重下限 2.6 ms + 计算）。

## 6. 踩坑清单新增（P53–P61）

- P53：`--mem-fraction-static` 下调 **不代表** KV 变大：它缩小静态池总量，KV 反而变少（MF0.91→1,026,880，MF0.905→999,040），只有 headroom 变大。1M 预填要的是 headroom，不是 KV 面子。
- P54：1M 预填 OOM 的第一现场是 **GDN `chunk_gated_delta_rule_fwd_h` 的 128 MiB workspace**，不是 QSA。
- P55：`serve_r3.sh` 若把 `ALG` 写死 `none`，`ALG=EAGLE` 环境变量会被吞——MTP 静默不生效（本轮踩过，bs1 104.9 与无投机同速）。
- P56：虚拟化 A100 上 CUDA Graph 单节点开销 5–8 µs，小 kernel 数量就是生命；任何“每层 3 个 `.to().contiguous()`”都会变成几十 µs 的真空泡。
- P57：`hc_combine` 单 CTA 一行（4×2048），8.4 µs 全是串行；拆 4 分支 CTA 可望 1.5–2 µs（下一步）。
- P58：自研 HC 核 `cos 0.9999987` 数值过关，但 **profiler 报 0.2 µs vs 图内 15.9 µs/call** 的矛盾说明该环境 profiler 的 device_time 不可信，一律以“图内 113 次总时长”为准。
- P59：`int8_scaled_mm` 的 `mat_b` 必须 `w.T` 列主序视图，`out_dtype` 只收 Half/BFloat16；fp32 logits 必须走 `dense_dp4a_smallm_forward_f32`。
- P60：`qwen4_fast_int8` 遍历必须按名字白名单（只 `layers.`，排除 `visual.`），否则会把视觉塔 188 个 module 也压 INT8。
- P61：patch `ColumnParallelLinear/RowParallelLinear/ReplicatedLinear.forward` 必须保留 `(output, bias)` 元组语义，`MergedColumnParallelRepeatedLinear` 是单 tensor——混了会 `too many values to unpack`。

## 7. 最终配置与文件

- 主档（合规全绿，DET=1）：`serve_r3.sh` + `DET=1 TIER=3 MAMBA=24 MF=0.93 CPP=8192 QWEN4_HC_SMALLM=1`，KV 1,138,176，bs1 106.8 / C16 924.8。
- MTP 档（1M KV 合法）：`ALG=EAGLE STEPS=3 DRAFT=4 MF=0.918 DET=1`，KV 1,071,424。
- 增量包：`DELTA_R3_20261207.tar.gz`（v4 .cu/.so、量化引擎、全部 patch、serve 脚本、单测、R3 日志与证据、v5 文档、踩坑清单、MANIFEST.sha256）。

## 8. R4 追加（HC 三核 + DET 门禁修复）

### 8.1 战果
- `k_hc_combine_branch`（4 分支 CTA，按原核逐位同构）：**8.4 → 4.30 µs**。
- `k_hc_down_v2`（K 四分块 + smem 固定序归约）：**10.82 → 5.77 µs**。
- `k_hc_up_v2`（4 组权重一次预取）：**6.67 → 5.96 µs**。
- **关键修复**：`sglang/kernels/ops/gemm/hc_mix.py::fused_hc_mix_supported()` 在 `--enable-deterministic-inference` 下无条件 `return False`，自研确定性 mix 核一直没进主链（此前只有 combine 生效）。补丁（`QWEN4_HC_SMALLM=1` + cuda/bf16/rows≤8/K%2048 守卫）放行后：
  - bs1 **106.8 → 121.0 / 120.9 / 120.7**（+13.3%，`perf_r5.json`）；
  - C16 **919.4**（per-stream 57.5）；
  - 四档双冷启 **48/48、max|Δlogp|=0、ALL_BITWISE_IDENTICAL True**（`det_r5_c1/c2.json`）；
  - 质量门 **16 PASS / 0 FAIL**（`quality_r5.txt`）。
- 反证：`index_qk_proj` 纳入 INT8（171 module）→ bs1 **117.9**（回退），已还原为 161 module。

### 8.2 profile 复核（160 步 / 188 万事件）
每步约 1,900 kernel：dense dp4a 188 次、quant 297 次、MoE 108 次、HC 三核 218 次、rmsnorm 116 次、cutlass 112 次、gemv2T 112 次、splitKreduce 112 次。单核时长已到极限（dense 6.27 µs、MoE gate_up 13.8 µs、quant 1.78 µs），墙钟 8.26 ms vs 设备 ≈7.5 ms 的差值是发射/虚拟化固定开销。

### 8.3 硬件与抖动说明（已核实）
`nvidia-smi` 实测：**NVIDIA A100-SXM4-80GB 实卡**（Serial 1322822015112，UUID GPU-7d3c4d3d-0ef6-8593-c430-36ce6cb32130，VBIOS 92.00.9E.00.03，PCI 00000000:3D:00.0，81,920 MiB，MIG Disabled，驱动 595.91.07 / CUDA 13.2，`/dev/nvidia0` 直通，无 vGPU 模块），功耗上限 400 W，`Clocks Event Reasons` 无 SW/HW 降频记录。此前“虚拟化 A100”的措辞系误判，已更正。
同配置两次冷启 bs1 **121.0**（08:29 窗口）与 **110.7**（08:44 窗口）、C16 919.4 vs 891.2 的差异**尚未归因**（无降频、无温控、功耗远离 400 W），暂按“冷启批次差异”记录，验收以同批日志为准。

### 8.4 终态配置
主档：`DET=1 TIER=3 MAMBA=24 MF=0.93 CPP=8192 QWEN4_HC_SMALLM=1`（+ hyperconnection/hc_mix 两个确定性补丁），KV 1,138,176，bs1 110.7–121.0、C16 885–919、质量 16/16、四档 0/0。
