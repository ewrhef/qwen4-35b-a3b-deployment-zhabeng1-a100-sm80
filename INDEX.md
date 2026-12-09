# INDEX —— 目录地图

> **开源仓库版说明（2026-12-10）**：在原始基础包之上新增 `iterations/`（ZB1_ITER_01）、`pod_snapshot/`（Pod 真实源码拉取）、`handoff/`（交接包）、`docs/`（迭代与归档文档）；移除 `ACCESS/`、二进制、权重、原始聊天记录。原 `INDEX.md` 中的路径均已保留，可直接使用。

| 路径 | 大小 | 内容 |
|---|---|---|
| `code/V11_1_current_base` | 1.5 MB | V11.1 全量包，生产底座的来源（APPLY、payload、moe_cfg、docs 01–09、tests） |
| `code/V6_FINAL` | 1.9 MB | V6 补丁、v6.cu/.so、日志（覆盖在 V11.1 之上的是这 7 个补丁） |
| `code/V11_2_R1` | 0.1 MB | V6best-on-V11 启动脚本、perf_v6_same_ruler.py、humming v112 |
| `code/DEPLOY_V6BEST` | 0.0 MB | 12/09 用户上传的 V6best 部署件 |
| `code/V10_ULTIMATE` | 1.1 MB | V10 原始包 |
| `code/V10_5_SANITIZED_REVIEW` | 1.8 MB | V10.5 独立审查（Codex）及测试 |
| `code/QAPI_V6_LOOP2_FINAL_20261209.tar.gz` | 43.8 MB | **12/09 收盘包**：QAPI 源码 main_zh.go + 生产二进制、pod 生产脚本（serve_v6_c16_loop2.sh、k2r.sh）、各轮 delta、perf JSON |
| `history/V11_FINAL_DELIVERY` | 16.3 MB | V11.1 执行 agent 的交付：PROGRESS、GLM-5.4 咨询记录、bench JSON、全部 g1–g14 日志 |
| `history/sglang_era_docs` | 0.1 MB | TASK_ANCHOR、V10_READ_MEMORY、00_接管工作台、V6_EXACT、v6/v7 FINAL、部署方案 v2–v4 |
| `history/FINAL_SPRINT_20261207` | 0.6 MB | “强 AI”v6 指导原文（66KB）+ 状态快照 |
| `history/bundle_baseline` | 19.9 MB | 12/07 BUNDLE：踩坑清单 P01–P41、MFU 原始数据、早期脚本、profiler |
| `history/delta_stage` | 7.4 MB | R3–R6 脚本和全部日志（含 V6 的 perf_mtp1m_*.out、det、prefill1m） |
| `history/pod_logs_20261208` | 9.8 MB | 12/08 Pod 日志全集（OOM 前） |
| `history/work` | 33.9 MB | 本机 work 目录：v6_exact 证据、qapi 工作区、ssh 管道 |
| `history/strata_era` | 89.4 MB | Strata 时期：01_用户要求全集、本会话主文档（544KB，F.18 全部章节）、handover、Strata 源码、loop_adapter.cu、qapi 源码 |
| `history/agent_records` | 33.0 MB | USER_MESSAGES_VERBATIM.md（333 条原话）、MAIN_AGENT_TRANSCRIPT_SLIM.md、全部子 agent 原始 trajectory |
| `ACCESS` | 40.4 MB | 凭据与连接方式（见 ACCESS/README.md） |

根目录：`00_START_HERE.md`、`GOAL.md`、`RULES.md`、`PROGRESS.md`、`VERDICTS.md`、`HISTORY.md`、`ENV.md`、`REQUIREMENTS.md`、`PROTOCOL.md`、`INDEX.md`

**不在包内**（体积大或与本项目无关）：模型权重（约 61GB，在 HF/Pod）、两份 loop adapter 二进制（在 HF/Pod，sha 记录在 ENV.md）、`handoff/` 2.35GB 原始分卷、`vps/` 中其他项目、`extra/`（hermes/qoder/astrbot 等）、`Qwen4_A100_ALL_EVIDENCE_20261208.tar.gz` 335MB（内容与本包 history 大部分重复）、64MB 的 profiler trace。原件仍在用户电脑 `C:\Users\<USER>\.gemini\antigravity\scratch\qwen4_a100_v10_ultimate\` 及整包 `FULL_WORKSPACE_20261209.tar.gz`（sha f426831f…f3dd）。

## v1.1 变更（2026-12-10）
- 新增 `history/supplement_v1_1/`（缺件补齐，说明见其 README.md）、`code/ZB1_PULL_20261209_132457.tar.gz`（Pod 真实源码）
- 删除 Strata-main 的 apps/bench/metal/sycl/tests/tools/packaging，删除重复的 work/qapi/bundle_ro、verify/d2x
- GOAL.md 勘误：PLE NVMe“只慢 1.5%”作废
- **注意：根目录 10 份 .md 是 12/09 在未通读原件的情况下写的摘要，只能当索引。结论以 history/ 原件为准；v2 会在通读原件后重写**
