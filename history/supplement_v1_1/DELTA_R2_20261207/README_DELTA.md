# DELTA-R2 · 本轮增量包（相对上一份 580 文件全量包）

生成于 2026-12-07（pod /data/control/DELTA_R2）。**只含本轮新增/修改**；旧全量包（BUNDLE_A100_Qwen4_20261207.tar.gz，5.1 MB，580 文件）里已有的历史内容不重复打包，仅在本文给出映射。

## 0. 一句话结论
本轮把「确定性」从“短档假通过”做到 **455/1797/4056/8500 四档跨进程 `max|Δlogp|=0`**，把 det 档 C16 从 228.5 拉回 **681.9（dp4a 693.7）**，双模态（jpg+mp4）与 16 项质量门全通；A1/A2、1M 单请求、E 带宽、D MFU **仍未达标**，原因与位点如下，全部有日志。

## 1. 目录
```
docs/            终版部署方案 v4 + 踩坑清单 v4（P42–P52）
patches/         4 份源码 diff（qsa_indexer / w8a8_int8 / moe_config / model_runner(空,审计留证)）
cuda/            qwen4_sm80_ops.cu + 已编译 qwen4_sm80_ops.so（107,952 B）
scripts/         本轮全部脚本（启动、四档 dump/比对、prefill、双模态、质量门、dp4a、patch 脚本）
logs_json/       四档确定性 JSON、质量门 JSON、双模态 JSON、prefill/perf 结果、dp4a 精度日志
logs_extract/    sglang 启动/崩溃/OOM/TFLOPS 证据行（截取，非全量）
config/moe/      6 份 triton_3_8_0 分档 JSON（含 _down，N 均为 512/1024/2048）
config/model_add/chat_template.jinja（多模态关键，原模型目录缺失）
config/env/      serve_final.sh（线上定版）、serve_mtp.sh（MTP 档）、k2r.sh（启动器）
MANIFEST.sha256  关键文件校验
```

## 2. 映射：这些改动覆盖旧包的哪些部分
| 旧包内容 | 本轮改动 |
|---|---|
| `sglang_*` 历史日志 | 新增 `logs_extract/*` 证据行（不再全量） |
| 旧 `moe_dp4a.cu`（4 bug 版） | 被 `cuda/qwen4_sm80_ops.cu` 取代（3 核合一） |
| 旧 det JSON（短档） | 新增 `det_G5A/B.json`、`det_F4DA/B.json`（四档） |
| 旧 `final*.sh` | 新增 `final4.sh`（四档+prefill+perf 定版）、`dp4a_perf.sh`、`gdet5.sh` |
| 旧部署方案 v2 / 踩坑 v3 | 被 `docs/` 两份 v4 取代 |
| 旧 MoE JSON（N=2048 命名错） | `config/moe/*` 正确 6 份，包内路径 `/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/` |

## 3. 线上最终配置（det 定版，当前运行中）
环境变量：`QSA_TOPK_TORCH_MAX_ROWS=8192`、`QSA_DECODE_TOPK_TORCH=1`、`SGLANG_NOOP_BATCH_INVARIANT=1`、`SGLANG_MOE_CONFIG_FORCE=1`、`LD_LIBRARY_PATH=/opt/conda/lib`
启动参数见 `config/env/serve_final.sh` 与 `k2r.sh`；实测 `max_total_num_tokens=1081664`、`available_gpu_mem=3.66 GB`、两份 MoE JSON 均命中、`oom_kill 0`、`anon≈5.08 GiB`。

## 4. 四份关键补丁
| 文件 | 作用 |
|---|---|
| `qsa_indexer_detdecode.diff` | `select_decode_tokens` 的 `use_fast_topk` 末尾加 `QSA_DECODE_TOPK_TORCH` 开关，decode 回到 `_qsa_topk_torch → _qsa_canonical`（**P42 真因**） |
| `w8a8_int8_dp4a.diff` | `W8A8Int8MoEMethod.apply` 在 `x.shape[0]==1` 时走 `moe_dp4a_m1_forward`；capture 守卫 + 权重后处理预分配 bf16 scale 副本 |
| `moe_config.diff` | det 模式早退加 `and SGLANG_MOE_CONFIG_FORCE != "1"`，放行静态 tile JSON |
| `model_runner.diff` | **空 diff**（该处未改动，包内为审计留证） |

## 5. 实测数字（全部可在 logs_json / logs_extract 复核）
- **G（确定性）**：455 / 1797 / 4056 / 8500 → 双冷启 48 步 `ids_equal=True`、`max|Δlogp|=0`（`det_F4DA/B.json`、`det_G5A/B.json`）。
- **H（质量门）**：16/16（`quality_k2_sglang.json`）。
- **双模态**：图 347 ptok / 300 image tokens（答 A100-OK739、上红下蓝）；视频 276 ptok / 216 video tokens（答红绿蓝、白块右移）。
- **C（真长度 prefill）**：1K 5,797｜4K **10,924**｜8K **12,151**｜32K 11,619｜90K 10,356｜176K **9,320**（18.88 s）｜1M **失败于 ~640k**。
- **B（decode）**：bs1 70.6（dp4a 77.2）｜C16 681.9（dp4a 693.7，per-stream 43.4）；单步 ≈12.97–14.16 ms / 7.49 GB → **≈577 GB/s**（E 未达 1,100）。
- **A2（MTP）**：bs1 **189.2 t/s**、C16 **866.9 t/s**，但 KV 只剩 **593,984**（违 1M 约束）→ 仅可选档。
- **1M OOM 位点**：`sparse_attn.py:352 pack_qsa_prefill_kv` 的 `torch.empty 632 MiB`；KV 池足够，卡在**整段 L 物化**。
- **D（MFU）**：引擎自报 56.20@7,957 / 66.68@8,202 / 65.11@9,060 TFLOPS/s，8K 外推 ≈98.6 TFLOPS → 混合 26.3% / INT8 口径 15.8%。

## 6. 未达标（明确台账，不要当成已完成）
A1 单流 150–165（现 70.6/77.2）｜A2 ≥300（现 189.2 且 KV 违规）｜E ≥1,100 GB/s（现 577）｜D 32–42%（现 26.3）｜1M 单请求（现 ~640k OOM）｜`qsa_det_topk` 与 `dense_dp4a_m1_forward` **只编译未接主链**｜S6 安全子集 INT8 **未落地**。

## 7. 下轮唯一起点（已定位到行）
1. `pack_qsa_prefill_kv` 分段 pack（≤8192 tok / ring buffer），峰值从 1 GB 压到 ≤64 MB → 1M 通。
2. S6：`lm_head` + `linear_attn.{in_proj_qkv,in_proj_z}` + `self_attn.{q,k,v}_proj` + `shared_expert.{gate,up}_proj` 量化（省 1.95 GB/step），`W8A8Int8LinearMethod.apply` 在 `M==1` 调 `dense_dp4a_m1_forward`。
3. S6 省出的 1.95 GB 回补 KV 后再开 MTP，A2 才合法。
