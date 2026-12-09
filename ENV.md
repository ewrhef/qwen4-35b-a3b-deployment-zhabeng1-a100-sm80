# ENV —— Pod 环境、路径与恢复

> **开源仓库版说明（2026-12-10）**：`ACCESS/`（SSH 私钥、隧道 token、CF 账户凭据）不在本仓库；Strata 专有源码（`loop_adapter.cu/.hpp`、`strata_rebuild_src/`）与模型权重、编译产物也未收录。文中相关路径仅用于说明原始环境。

## 1. 硬件与平台
- **平台**：书生 InternLM 开发机 / 训练任务平台（discovery.intern-ai.org.cn），单卡 A100-SXM4-80GB，4 vCPU，主机内存 16GiB（cgroup，swap 0），约 60 算力点/小时。
- **GPU**：sm_80，HBM 2,039 GB/s，BF16 312 TFLOPS，INT8 624 TOPS。不支持 FP8/FP4 Tensor Core，也没有 PDL。`nvidia-smi -lgc` 没有权限。
- **磁盘**：`/opt` 约 3.5T，属于临时容器层，**容器重建后会清空**；`/data` 30GB JuiceFS，持久保存；`/code` 30G，**不要用**。
- 主机名会随重建变化（历史上出现过 `tj-7df0b…`、`<POD_HOSTNAME>…`）。

## 2. 软件栈（V11.1 快照）
- Driver 595.91.07 / Runtime CUDA 13.2 / **nvcc 12.8**（`/usr/local/cuda-12.8`）/ Python 3.11（`/opt/sglang-venv`）
- torch 2.14.1（cu130）/ triton 3.8.0 / **sglang 1.0.0** / sglang-kernel 0.4.11 / flashinfer 0.7.4 / flash_attn 2.8.3（源码裁剪编译，forward-only）/ humming-kernels 0.1.18–0.1.20 / transformers 5.19.0
- ABI 隐患：torch 的 CUDA 主版本和 nvcc 不一致，`cpp_extension.py` 里的版本检查被改成了 warning。FlashInfer JIT 曾因 CUDA 13 的 CCCL 头文件报错，已修 `sampling.cuh`。

## 3. 关键路径（Pod）
| 路径 | 内容 |
|---|---|
| `/opt/models/qwen4-int8-w8a8` | Avesed/Qwen4-35B-A3B-INT8-W8A8（约 61GB，20 个 shard） |
| `/opt/models/qwen4-int8-loop2` | 56 虚拟层模型目录（`prepare_loop_model.py` 生成，大部分是软链接；shard9 指向 c93e MTP） |
| `/opt/sglang-loopus/adapter/loopus_adapter.pt` | yhfgyyf LoopUS adapter（131,738,915 B）；HF 原始地址 `yhfgyyf/loop-Qwen4-35B-A3B-FP8` |
| `/opt/sglang_a100/` | 启动、测速、补丁脚本（`k2r.sh` / `k2r_v11.sh` / `serve_*.sh` …） |
| `/opt/qwen4_sm80_ops_v4/v6/v11.so` | 自研 sm80 算子 |
| `/opt/sglang-venv/lib/python3.11/site-packages/sglang/…` | 被修改过的 SGLang 文件，清单见 `code/V11_1_current_base/FILES.tsv` 和 V6 补丁 |
| `/data/a100_qwen4_snapshot/` | 4.2GB 快照，**是 V10 原始版，不是当前生产**；`bootstrap_from_data.sh` 用来恢复 |
| `/data/qapi/` | QAPI 二进制、`start_gateway_loop2.sh` |
| `/data/*.token`、`/data/.sglang_admin_key` 等 | 凭据（不打印） |
| `/data/logs/` | 部分历史日志 |
| `/data/v6_deploy/backup_20261209_000317` | V11.1 旧文件备份 |

## 4. Strata 参考（用于 loop 移植和金标准对照）
- Strata 官方 loop adapter：HF `strata-engine/Qwen4-35B-A3B-Strata` 中的 `Qwen4-35B-A3B-Loop.safetensors`（147,355,424 B，sha256 `072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2`）
- Strata 0.1.74 的 loop 实现源码：`history/strata_era/zbs/work/strata-0174/loop_adapter.cu|hpp`；完整 Strata 源码：`history/strata_era/zbs/strata_rebuild_src/Strata-main/`（docs 里有 LOOPED_ADAPTER 文档）
- Strata 时期生产参数：`--loop-adapter … --loop-passes 2 --loop-coda universal --loop-cd-think-ids 248068 248069`，配合 serve 侧的 `loop_direct_t1=true`（`enable_thinking=false` 时自动降为单 pass）
- Strata 时期使用的 GGUF：Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL`（文件清单和 sha 见 strata_era 主文档）

## 5. 访问方式
见 `ACCESS/README.md`。SSH 经 Cloudflare Access 隧道连入，`ssh -F ACCESS/ssh/config <POD>`（需要先改路径），单条命令往返约 0.45–1s。

## 6. 恢复
- **当前没有经过演练、确认可用的“生产级”恢复流程**。ITER_01 的第一项任务就是把当前生产完整快照到 `/data`（venv 中被修改的文件、`.so`、启动脚本、adapter、QAPI），并实际演练一遍恢复。
- 模型权重不进 `/data`（容量不够），恢复时从 HF 镜像（`hf-mirror.com`，或国内 ModelScope）用 `fast_fetch_model.py` 重新下载。
