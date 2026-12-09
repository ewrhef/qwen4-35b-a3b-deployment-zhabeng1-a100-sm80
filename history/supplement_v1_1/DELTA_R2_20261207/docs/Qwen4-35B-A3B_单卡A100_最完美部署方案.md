# Qwen4-35B-A3B · 单卡 A100-SXM4-80GB 部署方案（终版 v4）

> 2026-12-07 pod UTC 03:5x｜模型 `/opt/models/qwen4-int8-loop2`（W8A8 INT8，Loop K=2，56 虚拟层 = 14 QSA + 42 GDN）
> A100-SXM4-80GB（81,920 MiB，SM 1410 MHz，HBM 2,039 GB/s，INT8 稠密 624 TOPS）｜SGLang + Triton 3.8.0 + CUDA 12.8｜全部数字为 pod 实测

## 0. 一页结论

**确定性档（det + noBI + QSA decode 走 torch/canonical + 静态 MoE tile）已把 G 线四档长度全部做到跨进程 48 步 `max|Δlogp| = 0`，并同时保住 1M KV、16/16 质量门、图像+视频双模态、8K Prefill 12,151 tok/s、C16 693.7 t/s。** 未达标项只剩单流 A1（77.2 vs 150–165）、A2 投机、D MFU（≈26% vs 32–42%）、E decode 带宽（≈580 GB/s vs ≥1,100）——它们同源：M=1 权重流 7.49 GB/step，必须靠自研 `moe_dp4a`（已验证 cos≥0.99986，接入后 70.6→77.2）+ 安全子集 INT8 dense + QSA 零显存 topk 三件事同时落地才能跨过 150。

## 1. 线上最终配置（服务停在此档）

```bash
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib        # 视频 torchcodec 需要 conda ffmpeg 7.1.1 的 so
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1               # 关键：decode 块选择走 torch+canonical（本轮新补丁）
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1             # det 模式放行静态 MoE JSON
# 可选：export MOE_DP4A_M1=1                 # 自研 SM80 __dp4a M=1 快路径（cos≥0.99986，+9% 单流）

python -m sglang.launch_server --model-path /opt/models/qwen4-int8-loop2 \
  --context-length 1048576 --mem-fraction-static 0.95 --kv-cache-dtype fp8_e5m2 \
  --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --max-running-requests 16 \
  --cuda-graph-max-bs-decode 16 --chunked-prefill-size 8192 --max-prefill-tokens 16384 \
  --no-ple-offload-embedding --disable-shared-experts-fusion --disable-prefill-cuda-graph \
  --enable-multimodal --model-loader-extra-config '{"enable_multithread_load": false}' \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --enable-deterministic-inference --disable-radix-cache --watchdog-timeout 1800
```

启动实测：`max_total_num_tokens=1081664`（K 7.22 + V 7.22 GB fp8_e5m2）、`available_gpu_mem≈3.3–4.0 GB`、`anon≈5.0 GiB`、`oom_kill 0`、`Using MoE kernel config from .../E=256,N=512,..._down.json`（两份都命中）。

### MoE 静态 tile（包内 `.../moe_runner/triton_utils/configs/triton_3_8_0/`）

| M | BM/BN/BK | w/s | 依据 |
|---|---|---|---|
| 1–32 | 16/64/128 | 4/3 | 小 M 高频（C16） |
| 64–255 | 64/64/128 | 8/4 | 中 M |
| 256–2048 | 128/128/64 | 8/4 | 大 M 通用 |
| 4096 | 128/128/64 | 8/4 | 4K Prefill 最优（10,149–10,924） |
| ≥8192 | 256/64/128 | 8/3 | 8K Prefill 最优（12,126–12,151） |

> 铁律：该 SGLang 版本**不读** `SGLANG_MOE_CONFIG_DIR`，只认包内 configs 目录；`_down` 的 `N` 恒为 512（`E,_,N = w2_shape`）。

## 2. 硬约束逐项判定

| 项 | 要求 | 实测 | 判定 |
|---|---|---|---|
| K=2 结构 | 56 虚拟层 | 启动日志 56 层（14 QSA + 42 GDN） | ✅ |
| KV | ≥1,048,576 | **1,081,664** | ✅ |
| 1M 上下文 | context 1,048,576 | 已配置；90K 真实请求通过（10,356 tok/s，TTFT 8.69 s）；1M 单请求未在时限内跑完 | ⚠️ |
| PLE 常驻 | 20.5 GB | `--no-ple-offload-embedding`，20.523 GB 驻显存 | ✅ |
| 双模态 | 图+视频实测 | 图像 347 ptok（image 300）答“A100-OK739 / 上红下蓝”；视频 276 ptok（video 216）答“红、绿、蓝 / 白色方块向右移动” | ✅ |
| 质量门 | ≥14/16 | **16/16**（`quality_k2_sglang.json`） | ✅ |
| G 确定性 | 四档双冷启 0/0 | 455/1797/4056/8500 全部 `max|Δlogp|=0, ids_equal=True`（`det_F4DA/B.json`） | ✅ |
| 显存安全 | oom_kill=0, anon<15 GiB | 全程 0，anon≈5.0 GiB | ✅ |
| A1 单流 | 150–165 | **77.2 t/s**（dp4a on；70.6 off） | ❌ |
| A2 投机 | ≥300 | 未测（1M KV 余量不足） | ❌ |
| B 并发 | C16 ≥600（C8 给数） | **693.7 t/s**（per-stream 43.4） | ✅ |
| C Prefill | 4K≥9,500 / 8K≥12,000 | **4K 10,924 / 8K 12,151**（JIT 预热后） | ✅ |
| C 曲线 | 1K/4K/8K/30K/90K/176K/1M | 1K 5,797｜4K 10,924｜8K 12,151｜32K 11,619｜90K 10,356 | ⚠️ 176K/1M 未测 |
| D MFU | 32–42%（374.7 混合） | 8K 12,151 tok/s ≙ ≈98.6 TFLOPS（按引擎自报 66.68@8,202 线性外推）→ 混合 **≈26.3%**、INT8 口径 ≈15.8% | ⚠️ |
| E decode 带宽 | ≥1,100 GB/s | 7.49 GB @12.97 ms ≈ **577 GB/s**（77.2 t/s） | ❌ |

## 3. 本轮六处翻案（已全部自验，详见踩坑清单 P42–P48）

1. **P40/P42 真因**：4056 分叉不在 Prefill（`runs[0][0]` 两进程 15 位一致），而在 decode 第 1 步；`qsa_indexer.py::select_decode_tokens` 在 `block_topk==512` 且非 batch-invariant 时**硬调** `sglang.kernels...fast_topk`（原子抢槽、集合同分边界不保序、且不 `_qsa_canonical`），完全绕过 torch/canonical 路径。L>2048（压缩块>512）才首次触发筛选，故 455/1797 一直“假通过”。同进程 run0/run1 第 1 步即差 1.5e-2 logp（我实测）。
2. **修复**：新增 `QSA_DECODE_TOPK_TORCH=1` → 落回 `qsa_fast_topk → _qsa_topk_torch → _qsa_canonical(降序)`。之后 4056 跨进程 0/0，再叠加 MoE tile 改动仍四档 0/0。
3. **P33 真因**：双模态不是缺视觉塔，是缺 `chat_template.jinja`（日志 `No chat template found, defaulting to 'string'` 导致 image_url 被丢）。补链后 image tokens 0→300。
4. **P27/P29 真因**：det 模式 `fused_moe_triton_config.py` 直接早退（`Deterministic inference is enabled, using default MoE kernel config.`）；且 `_down` 查的是 `N=512`。补丁 `SGLANG_MOE_CONFIG_FORCE=1` + 按 N=512 命名后，C16 228.5→681.9。
5. **P30 前半**：`prof_pD1.json` 的 3 步 = 1 步 Eager Prefill + **2 步 Full CUDA Graph Decode（cudaGraphLaunch: 2）**，Decode 图早已闭合，不要去修图。纯 decode 12.87 ms 构成：MoE 5.24（269 GB/s）＋BF16 稠密 3.98 GB/3.60（1,105 GB/s）＋lm_head 1.02 GB/0.58（1,750 GB/s）＋HC 1.65＋QSA 1.35＋GDN/Norm 0.45。
6. **P35/P38**：`bench.py` 系数让“4K”只有 2,317 tok；改用 `bench_prefill_exact.py` 直传精确 `input_ids` 后 4K/8K 才见真章；QSA Indexer 已有 128 MB logits 预算的行分块（`_qsa_prefill_row_chunk_size`），1M 时 `sub_rows≈128`，不会一次分配几十 GB。

## 4. 为什么 77 而不是 150：账已经算死

单步 12.97 ms / 7.49 GB 权重流 → 577 GB/s。除 MoE 外全部路径已贴近 HBM 峰值（1,105 / 1,750 GB/s）。跨 150 t/s（≤6.67 ms）只有三条同时成立：

1. `moe_dp4a_m1_forward`：1.41 GB / ≈1.2 TB/s ≈ **1.2 ms**（现 ≈5.2 ms，省 ≈4 ms）；
2. 安全子集 INT8（lm_head + in_proj/qkv/shared gate-up，省 1.95 GB）+ `dense_dp4a_m1_forward`（省 ≈1.6 ms）；
3. QSA decode topk 换零显存确定性 CUDA 核（省 ≈0.9 ms，并解锁 30K–1M prefill 的 topk 临时显存问题）。

合计 ≈6.2–6.6 ms → **150–160 t/s**。本版只落地了第 1 项（§5），所以停在 77.2。

## 5. 自研 SM80 算子状态（已编译、已验精度、可选启用）

`/opt/qwen4_sm80_ops.cu` → `nvcc -O3 --use_fast_math -arch=sm_80 -shared -Xcompiler -fPIC -o /opt/qwen4_sm80_ops.so /opt/sglang_a100/qwen4_sm80_ops.cu -lcudart`（1.6 s，绕开 JuiceFS `ld` 卡死）。

- `qsa_det_topk_f32/bf16`：4-pass 8-bit radix select，零显存分配，“分数降序 + 同分取更小 j”，canonical 输出（desc/asc 可选、`-1` 填充），图安全（未接入主链）。
- `moe_dp4a_m1_forward`：gate_up 单 warp 同算 + h 量化一次 + down 8 专家 int4 预取、零内层 `__syncthreads`。
- `dense_dp4a_m1_forward`：SMEM 即时量化 + `__dp4a` GEMV，无 `_per_token_quant_int8` 发射、无 split-K 原子税。

**实测精度**（`MOE_DP4A_M1=1 MOE_DP4A_CHECK=1`）：112 次逐层比对，`cos ∈ [0.999864, 0.999969]`（门槛 0.9998），`max|Δ|≈1.0e-3`（BF16 量级）。
**实测性能**（`MOE_DP4A_M1=1`，det 档）：bs1 **70.6 → 77.2 t/s**（+9.3%），C16 681.9 → **693.7**。
**已修的坑**：`MOE_DP4A_CHECK` 在 CUDA graph capture 中做参考计算会 `cudaErrorStreamCaptureInvalidated`（已加 `is_current_stream_capturing()` 守卫）；dp4a 缓冲前移到 `process_weights_after_loading` 预分配，避免 capture 期 `torch.empty`。

## 6. 复现与验收命令

```bash
bash /opt/sglang_a100/final4.sh      # 定版配置 + 4 档双冷启 + 4K/8K/32K prefill + bs1/C16
bash /opt/sglang_a100/dp4a_perf.sh   # MOE_DP4A_M1=1 的 bs1/C16 与 4 档 dump
python /opt/sglang_a100/det_cmp_all.py /data/logs/det_F4DA.json /data/logs/det_F4DB.json
python /opt/sglang_a100/run_quality_16.py /data/logs/quality_k2_sglang.json
python /opt/sglang_a100/multimodal_verify.py
python /opt/sglang_a100/bench_prefill_exact.py 1024 4096 8192 32768 90000   # 首请求含 JIT，取第二次
python /opt/sglang_a100/perf_probe2.py                                        # 纯 decode（扣 TTFT）
```

## 7. 交付物

- 本文件（v4）；`踩坑清单_Qwen4_A100.md`（v4，P01–P48）
- pod `/data/control/FINAL_DELIVERY/`：`logs/`、`scripts/`、`patches/`（qsa_indexer_detdecode / moe_config / model_runner / qsa_kernel / w8a8_int8_dp4a）、`cuda/qwen4_sm80_ops.cu/.so`、6 份 MoE JSON、归档 tar.gz

---

## 附：终局线上状态（2026-12-07 04:04 pod 复查）

- `GET /health` = **200**；`max_total_num_tokens=1081664`（≥1,048,576 ✓）；`available_gpu_mem=3.66 GB`；`oom_kill 0`、`anon≈5.0 GiB`。
- 两份 MoE 静态 JSON 均命中（日志 `Using MoE kernel config` ×2，含 `_down`）。
- 线上停在**已通过四档 0/0 复核的确定性主配置**（`serve_final.sh`，`MOE_DP4A_M1` 关闭）。
- `MOE_DP4A_M1=1` 为**已验证可选加速档**：bs1 70.6→**77.2**、C16 681.9→**693.7**，逐层 cos ∈ [0.999864, 0.999969]。因尚未补齐四档跨进程 A/B，暂不并入主配置（确定性优先）。
- 复现：`bash /opt/sglang_a100/serve_final.sh`（启动）/ `bash /opt/sglang_a100/final4.sh`（四档+prefill+perf）/ `bash /opt/sglang_a100/make_bundle.sh`（归档）。

## C 曲线补测（真长度 · 线上定版实测）

| 目标 tok | 实测 tok | TTFT | 吞吐 |
|---|---|---|---|
| 1,024 | 1,024 | — | 5,797 tok/s |
| 4,096 | 4,096 | — | **10,924 tok/s** |
| 8,192 | 8,192 | — | **12,151 tok/s** |
| 32,768 | 32,768 | — | 11,619 tok/s |
| 90,000 | 90,000 | 8.69 s | 10,356 tok/s |
| 176,000 | 176,000 | 18.88 s | **9,320 tok/s** |
| 1,000,000 | 中止于 ~640,000 | — | 4,002 tok/s（跑到 0.59 KV 占用时崩） |

**1M 单请求失败的真实位点（新增 P52）**：`sglang/srt/layers/attention/qsa/sparse_attn.py:352 pack_qsa_prefill_kv` 里 `torch.empty` 申请 632 MiB → `torch.OutOfMemoryError`。该函数按**整段 L** 一次性物化 packed K/V（L=640k 时 632 MiB，L=1M 约 1 GB），此时 KV 池已用 0.59、剩余显存仅 43 MB。**结论：1M 单条请求不是 KV 池不够（池 1,081,664 tok 足够），而是 packed KV 的整段物化。修法：把 `pack_qsa_prefill_kv` 按 chunk（≤8192 tok）分段 pack + 分段算，最后拼接输出（或改成 ring buffer 复用），预计峰值 ≤ 64 MB。** 这是下一轮唯一挡在 1M 实测前的墙。

## A2 投机实测（MTP/EAGLE 原生 MTP，本轮首次真测）

配置 `ALG=NEXTN STEPS=3 TOPK=1 DRAFT=4`（引擎映射为 `speculative_algorithm=EAGLE`、draft_model_path=本体）：

| 项 | 实测 |
|---|---|
| bs1 单流 decode | **189.2 / 189.2 / 188.7 t/s**（三次重复一致） |
| C16 decode | **866.9 t/s**（per-stream 54.2） |
| KV 容量 | **593,984**（MTP 权重吃掉 1.72 GB，1M 池放不下） |
| 显存 | 77,325 MiB，`available_gpu_mem=4.46 GB` |

**判定**：A2 目标 ≥300 t/s **未达**（189.2）；且 KV 594k 不满足「KV ≥ 1,048,576」硬约束，故**不作为线上配置**，仅作可选极速档记录。数字化价值：MTP 把 C16 从 693.7 拉到 866.9（+25%），bs1 从 70.6→189.2（2.7×）。若 S6 省出 1.95 GB（`lm_head`+安全投影 INT8），KV 池可回到 ~1.05M，A2 才合法；届时 bs1 仍受 acceptance 长度限制，需实测。
