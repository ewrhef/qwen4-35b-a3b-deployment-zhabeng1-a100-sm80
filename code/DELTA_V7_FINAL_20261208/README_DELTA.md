# DELTA_V7_FINAL_20261208 — Qwen4-35B-A3B Loop K=2 / A100 终版增量包

基线：`BUNDLE_A100_Qwen4_20261207.tar.gz`（`bundle_baseline`，570 files / 21 MB）。

本包不是“新增文件集合”，而是**按 pod 绝对路径组织的 32 个差异文件**：

- `payload/opt/...` 与目标机 `/opt/...` 一一对应。
- `FILES.tsv` 给出每个文件的 `/opt/...` 目标路径、权限、类别、sha256。
- `APPLY.sh` 按 `FILES.tsv` 安装，覆盖前自动备份为 `*.bak.delta_v7_20261208`。
- `VERIFY_SHA256.sh` 只校验包内文件，不修改 pod。

## 旧包为什么不合格（已修）

旧包 `DELTA_V6_FINAL_20261207.tar.gz` 只按 `kernel/patches/scripts/tests/logs/docs` 分类，声明“相对 BUNDLE 全部是新增文件”，但漏了终版运行必需的文件：

| 漏项 | 为什么必需 | 后果 |
|---|---|---|
| `/opt/qwen4_sm80_ops_v4.so` + `qwen4_sm80_ops_v4.cu` | `serve_v6_fp8.sh` 的 `QWEN4_HC_SO` 默认指 v4；终版 `QWEN4_HC_INT8=0`，HC 走 v4 BF16 | 全新基线只有 `kernel/moe_dp4a.so`，没有 v4；启动直接缺库 |
| `sglang/srt/models/qwen4_loopus_port.py` | 支持 INT8 权重上做 LoopUS LoRA merge（按行 dequant→加 delta→重新量化） | 旧版 `add_delta` 只接受 BF16，INT8 权重会抛 `LoopUS merge needs BF16 weight` |
| `sglang/srt/speculative/eagle_worker_v2.py` | `_share_draft_io()` 把 draft 的 `embed_tokens`/`lm_head` 指向 target | 不包含则丢 0.96 GiB 共享收益，`[mtp-share]` 日志不会出现 |
| `sglang/srt/model_executor/model_runner.py` | 本轮实际运行的 model_runner 版本 | 用基线原版可能与 v6 patch 的调用点不一致 |
| `qsa/kernel.py`、`qsa/qsa_indexer.py` | `QSA_TOPK_TORCH_MAX_ROWS` 与 paged prefill 路径 | 8K/1M 路径参数不一致 |
| `fused_moe_triton_config.py` + 6 个 `E=256...json` | A100 上 INT8 W8A8 MoE 的 tuned config | 回退默认 config，MoE 小 M 性能掉档 |
| `torch/utils/cpp_extension.py`、`flashinfer/.../sampling.cuh` | CUDA 12.8 / C++20 构建修复 | 重建 flash-attn / flashinfer 时复现原报错 |

`k2r.sh` 与基线**完全相同**（sha256 `54b5269e...f65f5`），所以本包不放它；`serve_v6_fp8.sh` 直接调用基线里的 `/opt/sglang_a100/k2r.sh`。这就是“只给不同文件”的边界。

## 终版运行组合（必须按这个覆盖）

```bash
cd /opt/sglang_a100
QWEN4_HC_INT8=0 CPP=8192 MPT=8192 bash serve_v6_fp8.sh
```

- `serve_v6_fp8.sh` 默认 `QWEN4_HC_INT8=1`，**质量配置必须显式覆盖为 0**；`0` 时 `QWEN4_HC_SO` 指 `/opt/qwen4_sm80_ops_v4.so`，HC 走 v4 BF16。
- `QWEN4_HC_INT8=1` 的完整 HC INT8 实测质量 5/16，工具调用空 `content`，不能作为终版。
- `available_gpu_mem=2.49 GB`、`max_total_num_tokens=1048576`、`health=200`。

## 实测结论（未达到的部分不粉饰）

- A2：224.4 / 224.5 t/s（目标 ≥300，未达）
- C16：899.3 t/s wall / 1,169.9 t/s stream-best（目标 ≥1,400，未达）
- 8K Prefill：12,429.9 tok/s（目标 18K–24K，未达）
- 1M Prefill：未跑通（调度线程 CPU 95% 自旋、GPU 0–3%；200K 文本触发 `kill_process_tree`）
- 质量：`QWEN4_HC_INT8=0` 时 16/16 PASS
- FP4：显存 5.35 GB、1M+CPP=16384 成立，但 A2 16.7 t/s，按 A/B 98% 规则淘汰
- Draft 共享：**已落地**，`sglang_v6_fp8.log` 记录 `[mtp-share] ... freed 0.96 GiB (free 19.45 -> 20.40 GiB)`，不是“未落地”

## 目录

```text
payload/opt/...                 32 个目标文件，按绝对路径镜像
docs/Qwen4_A100_v7_FINAL.md     终版报告（已修正 mtp-share 误判）
logs/                           关键实测 JSON / boot log / 1M 失败输出
FILES.tsv                       目标路径 / 权限 / 类别 / sha256
APPLY.sh                        按 FILES.tsv 安装 + 自动备份
VERIFY_SHA256.sh                校验 payload 内文件
CHANGED_VS_BUNDLE.txt           逐文件相对 BUNDLE 的差异说明
MANIFEST.sha256                 包内所有文件 sha256
```

## 应用

```bash
tar -xzf DELTA_V7_FINAL_20261208.tar.gz
cd DELTA_V7_FINAL_20261208
bash VERIFY_SHA256.sh
sudo bash APPLY.sh
```

`APPLY.sh` 要求目标机已经装过基线 `BUNDLE_A100_Qwen4_20261207.tar.gz`（至少存在 `/opt/sglang-venv`、`/opt/sglang_a100/k2r.sh`、模型目录）。本包不包含模型权重、SGLang 原版源码树、`k2r.sh`。

## 回滚

`APPLY.sh` 覆盖前会把原文件备份为 `<目标路径>.bak.delta_v7_20261208`。回滚：

```bash
sudo bash RESTORE.sh
```
