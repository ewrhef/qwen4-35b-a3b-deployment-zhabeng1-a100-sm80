# Qwen4-A100 全量证据包（2026-12-08）

本包只排除模型权重、venv 二进制、CUDA `.o`/完整 CUTLASS 源码、以及与本任务无关的旧 handoff/extra 大目录；所有 Qwen4 日志、测试脚本、测试输出、profiler trace、历史增量包、旧 pod 日志、旧报告都在包内。排除项和大小见 `EXCLUDED.md`。

## 1. 包内目录

| 路径 | 内容 |
|---|---|
| `pod/logs/` | 当前 pod `/opt/logs` 全量 52 个文件：Boot1/Boot1b、QAPI、quality、prefill、perf、profiler、flash 编译、model 下载、v8 HC 离线测试、1M 测试、环境快照 |
| `pod/sglang_a100/` | 当前 pod `/opt/sglang_a100` 全量：所有 serve 脚本、测试脚本、patch 脚本、v6/v7/v8 `.cu`、`DELTA_V9_FINAL_20261208`、`BUNDLE_A100`、配置 |
| `pod/build_flash/` | flash_attn 2.8.3 的 `setup.py` 原版/裁剪版、`flash_api.cpp` 原版/no-split 版、手工链接的 `flash_attn_2_cuda.so`、源码 tar |
| `pod/so/` | `qwen4_sm80_ops_v4/v6/v7/v8.so`、v8 备份、v8 5-symbol 备份、失败的 v8hc.so |
| `pod/model_config/` | `qwen4-int8-loop2` 的 `config.json`、`generation_config.json`、`model_files.json`（不含权重） |
| `history/` | 历史全量：R2/R3/R4、V4、V6、V7、V8、V9 所有增量包/目录、`BUNDLE_A100_Qwen4_20261207`、`FINAL_SPRINT_20261207`、`bundle_baseline`、`delta_stage`、`verify`、`tmp_bundle`、`current_pod`（含旧 pod 71 份日志）、`prof_v9`（旧 profiler trace）、`work`（旧 QAPI/旧 trace/旧源码）、`old_handoff_sglang_a100`（旧 adapter/旧脚本） |
| `local/` | 本地所有 Qwen4 `.py/.cu/.sh/.md/.json`：v7/v8 addon、patch、fetch/build 脚本、旧报告、踩坑清单、`serve_v9_fp8.sh` |
| `00_INDEX.md` | 本文件 |
| `EXCLUDED.md` | 未打包项与原因、大小 |
| `SHA256SUMS` | 包内所有文件的 SHA256（生成后写入） |
| `TREE.txt` | 包内文件树（生成后写入） |

## 2. 当前唯一配置（Boot1b，PID 19418）

- 模型：`/opt/models/qwen4-int8-loop2`，`quant_method=w8a8_int8`，56 虚拟层 = 14 QSA + 42 GDN，`loop_config={physical_layers:40,start:12,end:27,k:2}`。
- 引擎：SGLang 1.0.0，torch 2.14.1+cu130，flashinfer 0.7.4，`127.0.0.1:30000`。
- 权重：主模型 `69.80 GB`；MTP draft `3.42 GB`；PLE 20.48GB 常驻（`--no-ple-offload-embedding`）。
- KV：`torch.float8_e5m2`，`#tokens=185024`，K 1.24GB + V 1.24GB；`max_total_num_tokens=185024`；`context_len=1048576` 只是配置值，实际服务上限 185,017。
- 关键 env：`QWEN4_HC_MODE=bf16`、`QWEN4_HC_INT8=0`、`QWEN4_HC_GATE_FUSE=0`、`QWEN4_FAST_INT8_TIER=3`、`QSA_DET_TOPK=1`、`QSA_DECODE_TOPK_TORCH=1`、`QSA_TOPK_TORCH_MAX_ROWS=16384`、`SGLANG_NOOP_BATCH_INVARIANT=1`、`CPP=8192`、`MRR=16`、`STEPS=3`、`DRAFT=4`。
- flash_attn：2.8.3 可 import；forward-only 构建，split-KV 未编译，后向 stub；当前 attention 仍见 `triton_attn`/`triton` 路径。
- QAPI：`<GATEWAY_BIN>`，`127.0.0.1:18080` → `127.0.0.1:30000`，公网 `https://<PUBLIC_API_DOMAIN>`；`-min-max-tokens 4096` 已写入脚本，但实测 64/512 的 `max_tokens` 未被抬高。

## 3. 测了什么、结果、原始证据

### 3.1 离线核测试

| 测试 | 脚本/输出 | 结果 |
|---|---|---|
| v8 BF16 HC down/up/combine | `pod/sglang_a100/test_v8_hc.py`；`pod/logs/test_v8_hc_full.out` | BF16 down M1/M4 `cos=1.0`、`maxdiff 1.8e-7/4.8e-7`；BF16 up `cos=1.0`、`maxdiff 9.3e-9`；combine `out_res maxdiff=0`、`out_norm cos=1.0`。PASS |
| v8 FP8 HC | 同上 | FP8 down `t2 cos=0.999998689, maxdiff=0.0021386147`；`sa cos=0.999991000, maxdiff=0.0087552667`。超过 `maxdiff<=1e-3` 硬门，FAIL；所以 Boot1 不用 HC FP8。 |
| v8 8-warp HC wrapper A/B | `patch_v8hc_wrapper*.py`；`nvcc_v8hc.log`；`test_v8_down_null2.py` | 包装后的 `hc_down_bf16_v8` null 路径输出全 0/错乱（cos 0.0115，maxdiff 2.9），FAIL；已回滚 known-good v8/v7 HC。 |
| pending ring 补丁 | `patch_ring.py`；`patch_ring.log` | 五文件已打，`py_compile` 通过；`build_pending_ring_slots` ratio=4/ring=8/positions 0..7 输出 `[8..15]` unique=8。PASS（局部）；`build_group_ring_slots` 单测断言写错，未完成真实 group 语义验证。 |
| MoE 64 行调度补丁 | `patch_moe64.py`；`w8a8_int8.py.bak.moe64` | `_v3_buffers` 扩到 64 行，guard `<=64`，`py_compile` 通过；Boot1b C16 从 605→935 证明生效。 |
| flash_attn 2.8.3 | `pod/logs/fa_install*.log`、`fa_api_compile.log`、`fa_link.log`；`pod/build_flash/` | import 成功 `2.8.3`；split-KV 未编译，后向 stub；这是 A2/C16 上不去的风险项。 |

### 3.2 在线性能（同一 Boot1/Boot1b 配置）

| 项目 | 原始输出 | 结果 |
|---|---|---|
| A1 MTP BS1 | `pod/logs/perf_v9_fp8.out`（Boot1）；`perf_v9_fp8_boot1b.out`（Boot1b） | Boot1 277.0/270.4/271.9 t/s；Boot1b 252.9/248.9/249.4 t/s。≥150 目标 PASS（这是 MTP 口径，不是无 MTP 口径）。 |
| A2 MTP 真实中文/代码 prompt | `pod/logs/a2_real_v9_fp8.out` | 中文 512 tok `3.4103s`，`149.84 t/s`（含 prefill）；代码 512 tok `3.6933s`，`138.36 t/s`。目标 300，FAIL。 |
| C4 | `pod/logs/c4c8_v9_fp8.out` | 1024 decode tok / 3.48s = 294.4 t/s，per-stream 73.6。 |
| C8 | 同上 | 2048 decode tok / 3.00s = 681.9 t/s，per-stream 85.2。 |
| C16 | `perf_v9_fp8.out`（Boot1）；`perf_v9_fp8_boot1b.out`（Boot1b） | Boot1 605.1 t/s（per-stream 37.8）；Boot1b 935.0 t/s（per-stream 58.4）。目标 1400，FAIL。 |
| Prefill 1K | `prefill_v9_fp8_warm1k4k.json` | 5363.3 t/s（warm；cold 134.5 是 JIT，不算）。 |
| Prefill 4K | 同上；`prefill_v9_fp8_1k_32k.json` | 11171.8 t/s（warm；cold 3003.8 是 JIT）。目标 ≥9500 PASS。 |
| Prefill 8K | `prefill_v9_fp8_warm8k32k.json`；`prefill_v9_fp8_1k_32k.json` | 11789.5 t/s（warm；cold 12397.3）。目标 ≥12000：warm 差 210，cold 过；按 warm 严格口径 FAIL。 |
| Prefill 32K | `prefill_v9_fp8_warm8k32k.json`；`prefill_v9_fp8_1k_32k.json` | 11514.9 t/s（warm；cold 8301.9）。 |
| Prefill 90K | `prefill_v9_fp8_90k176k.json` | 2849.3 t/s（cold/JIT，首次跑）。 |
| Prefill 176K | 同上 | 7070.5 t/s。 |
| Prefill 1M | `pod/logs/test_1m_v9_fp8.out` | HTTP 400：`Input length (1000000 tokens) exceeds the maximum allowed length (185017 tokens)`。FAIL。 |
| 1M KV 池 | `pod/logs/sglang_v9_fp8.log` | `#tokens: 185024`，不是 1,048,576。FAIL。 |
| C16 profiler | `pod/logs/prof_v8_c16`；`c16_prof_run.out` | 旧 32-token 短请求，accept 1.03–1.14，512 tok 100.9 t/s；仅作 kernel 占比证据，不作为 C16 成绩。 |
| BS1 profiler | `pod/logs/prof_v8_bs1`；`prof_bs1_req.json` | 6 步 top: `ampere_bf16_s16816gemm` 22.52ms、`k_hc_up_bf16_lr256_m<4>` 10.66ms、`k_moe_int8_gate_up_fused` 9.48ms、`k_moe_int8_down_fused` 6.76ms、`fused_moe_kernel` 6.72ms、`k_hc_down_bf16_m<4>` 5.55ms、`k_hc_combine_branch` 3.35ms。 |
| 双口径 MFU / 功耗 / 带宽 | 未跑 | 无数据，不编。 |

### 3.3 质量与多模态

| 测试 | 原始输出 | 结果 |
|---|---|---|
| 16 项质量（thinking） | `pod/logs/quality_v9_fp8.json`、`quality_v9_fp8.out` | **11/16**。FAIL：`markup_weather`（calls get_weather 但 content 空）、`markup_parallel`（0 calls）、`code_binary_search`（exec failed: binary_search is not defined）、`code_closure`（len=0）、`identity`（content 空）。 |
| 16 项质量（no-think） | `quality_v9_fp8_nothink.json`、`quality_v9_fp8_nothink.out` | **15/16**。仅 `markup_parallel` 0 calls。 |
| 图文/视频双模态 | `pod/sglang_a100/multimodal_verify.py`，未执行 | 未跑，无结果，不编。 |
| 四档 455/1797/4056/8500 双冷启 | 未跑 | 未跑，无 0/0 数据。 |
| MTP vs 无 MTP 贪婪等价门 | 未跑 | 未跑，无逐 token diff。 |

### 3.4 QAPI 公网

| 项目 | 原始输出 | 结果 |
|---|---|---|
| `/readyz` | `pod/logs/qapi_acceptance_20261208.txt` | 200，`status=ready`，`pool_tokens=185024`。 |
| `/v1/models` | 同上 | 200，capabilities `chat,completions,streaming,vision,video,tools,reasoning,responses,anthropic_messages,json_mode`；context_length 写 1048576，实际 185017。 |
| 公网文本 | 同上 | 200，但 `max_tokens=512` 时 `content=""`、`reasoning` 57 tokens、completion 59；文本最终内容为空，FAIL（至少当前请求）。 |
| 公网单工具 | 同上 | `get_weather` 正确，arguments `{"city":"北京"}`。PASS。 |
| 公网多工具 | 同上 | `get_weather` 仍正确，未复现旧 `weather` 改写。PASS（当前请求）。 |
| 旧 `weather` bug | `pod/logs/qapi.log`、`sglang_v9_fp8.log` | 历史日志有 `Tool 'weather' is not defined in the tools list`；重启后未复现，保留原始日志，不删。 |
| 公网真实图片/视频 | 未跑 | 未验收，不编。 |

### 3.5 1M 物理账

- 当前 checkpoint：`61.02GB` = INT8 32.21GB + FP8 PLE 20.48GB + BF16 8.32GB + lm_head 1.02GB + MTP 1.72GB + visual 0.89GB。
- 加载后：主模型 69.80GB + MTP 3.42GB + 当前 KV/mamba 2.48GB ≈ 75.7GB；FP8 1M KV 约 14GB；合计 ≈ 89.7GB > 80GB。
- 旧 pod 1M 是 W4A8：`w4a8_b1` KV 1,128,768，K/V 各 7.54GB；权重约 17–20GB，所以放得下。当前 W8A8 无法复制。
- 结论：在“W4A8 永久不做 + PLE 20.48GB 常驻 + 禁止 unified memory”同时成立时，Tier1 的 `KV>=1,048,576` 不可达；这是物理账，不是脚本没跑。

## 4. 历史包（全部在 `history/`）

- `DELTA_R2_20261207.tar.gz`、`DELTA_R3_20261207.tar.gz`、`DELTA_R4_20261207.tar.gz`
- `DELTA_V6_FINAL_20261207.tar.gz` + 目录
- `DELTA_V7_FINAL_20261208`（目录；本地无独立 tar）
- `DELTA_V8_FINAL_20261208.tar.gz` + 目录
- `DELTA_V9_FINAL_20261208.tar.gz` + 目录
- `BUNDLE_A100_Qwen4_20261207.tar.gz`、`BUNDLE_v4.tar.gz`、`DELTA_VS_BUNDLE_A100_Qwen4_20261207.tar.gz`
- `FINAL_SPRINT_20261207`、`bundle_baseline`、`delta_stage`、`verify`、`tmp_bundle`
- `current_pod/`：旧 pod 71 份日志 + 旧 site 源码（含 `qwen4_w4a8.py`）
- `prof_v9/`：旧 profiler trace `prof_v8_bs1.trace.json.gz`、`prof_v8_c16.trace.json.gz`
- `work/`：旧 QAPI、旧 profiler trace（`1796626509...trace.json.gz`）、旧源码/脚本
- `old_handoff_sglang_a100/`：旧 handoff 的 sglang_a100 全套，含 126MB `loopus_adapter.pt`
- 旧报告：`local/Qwen4_A100_v6_FINAL.md`、`Qwen4_A100_v7_FINAL.md`、`R6_FINAL_STATUS_20261207.md`、`00_接管工作台.md`、`TASK_ANCHOR.md`、踩坑清单等

## 5. 未完成/无数据（明确列出，不用“历史”补）

- Tier1：1M 预填、四档双冷启 0/0、MTP vs 无 MTP 等价门、图文/视频双模态、16/16 质量，均未全绿。
- Tier2：A2 300、C16 1400、8K warm 12000、1M 7K–10K 未达标/未跑；双口径 MFU、稳态/峰值功耗、C16 有效 HBM 带宽未跑。
- Draft 1 层 MoE 原地 INT8 + `moe_dp4a` 未实现；`Using default MoE kernel config` 未消。
- FP4 KV 路线未实测；stock SM80 NVFP4 未落地。
- QAPI 公网图片/视频未验收；QAPI 文本 content 为空需定位；`min-max-tokens` 未按预期抬高小 max_tokens。
- 最终 `Qwen4_A100_v8_FINAL.md` 未生成。

生成时间：2026-12-08 UTC。所有原始日志保持原样，未做截断改写。
