# supplement_v1_1 —— 基础包 v1.1 补齐件（2026-12-10，总控 AI）

v1 是按目录脚本整体复制的，对照三个原始文件夹（`scratch\qwen4_a100_v10_ultimate\`、`Downloads\`、`D:\迅雷下载\`）按**文件内容 sha256** 逐个比对后，补齐下列缺件。

| 目录/文件 | 内容 | 为什么重要 |
|---|---|---|
| `../../code/ZB1_PULL_20261209_132457.tar.gz` | 12/09 从生产 Pod 拉回的真实源码、cmdline、environ、server_info、启动日志（路径过深，保持 tar 不解开） | 所有补丁都要基于它写 |
| `PULL_FINDINGS.md` | 对上面这包的生效审计 | dp4a/Humming/HC 没生效等结论 |
| `ZB1_EVIDENCE_1.tar.gz` | ITER_01 中途证据：T00–T23 结果、summaries、7 个 BROKEN 档报错原文 | 第一轮真实口径数据 |
| `DELTA_R2_20261207/` | R2 整包：确定性 det_*.json、quality_k2_sglang.json、tier_scan2、dp4a 检查/测速、3 份 diff、多模态验证、1M/176K prefill | v1 HISTORY 引用了 R2 数字但没收原件 |
| `DELTA_V10_ULTIMATE_20261208_1816_downloads.tar.gz` | Downloads 里 12/08 18:16 那版 V10_ULTIMATE | 与 `code/V10_ULTIMATE` **不是同一版**，15 个文件内容不同 |
| `downloads_doc_variants/` | AUDIT_V6_CHECKLIST、Qwen4_A100_v7_FINAL、README_DELTA(V8)、start_ssh.sh、README_执行方、CHANGED_VS_BUNDLE 的另一版本 | 版本不同 |
| `all_evidence_extra/` | 来自 `Qwen4_A100_ALL_EVIDENCE_20261208.tar.gz` 的独有件（文件名用 `__` 压平原路径）：V7/V8/V9 的 MoE tile 配置 json、**当年改过的真 FA2 构建文件**（fa2_build__setup.py、flash_api.cpp 及 .bak）、local/ 早期脚本和 v7_addon_v2.cu/v7_combine_addon.cu、EXCLUDED.md、TREE.txt | T04 真 FA2 编不过，当年怎么编的看这里 |
| `strata_ornith/` | Strata 时期社区各家 Qwen4 模型/量化调研 au_*.json | 选型参考 |
| `strata_session_projcache/` | Strata 时期 DeepSeek harness 的会话缓存 | 可能有用户当时的对话原文 |
| `strata_zbs_bak/` | Strata 主文档 F18.186 前备份 | |

## 一个更正（MoE 配置）
- Pod 上 `int8_w8a8` 的 N=512/1024/2048 六个配置**都存在，但内容完全相同**（同一份 sha 6690e7…），像是一份通用 tile 被复制了六次；V7/V8/V9 delta 里的同名文件是**分别调过的**（N=512 一份、N=1024/2048 一份），和 Pod 上的不一样。
- 草稿模型报的缺失文件是 `E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB.json`（**不带 int8 dtype**，草稿 MoE 走 bf16），历史包里也没有这个文件，需要现场 tune。

## 同时删除了（不重要/重复，原件仍在用户电脑上）
- `history/strata_era/.../Strata-main/` 下的 apps（Web UI）、bench（社区其他显卡跑分）、metal、sycl（Apple/Intel 后端）、tests、tools、packaging，约 48MB。保留 src/include/serve/docs/strata_cli/strata_control 等引擎本体。Strata 的 loop 实现在 `history/strata_era/zbs/work/strata-0174/loop_adapter.cu|hpp`，没动
- `history/work/qapi/bundle_ro/`（与 history/bundle_baseline 完全重复）、`history/verify/d2x/`（与 verify/d2 完全重复）

## 有意不收（次要，原件在用户电脑）
- 豆包 agent 的 `.tmp-tool-results/`（199MB 工具输出原文，绝大多数是对已收录文件的 grep/cat）
- 与 Qwen4 无关的旧项目 `extra/`（hermes/qoder/astrbot/opencraft）、handoff 自解压包和分卷（与 vps 目录重复）、`FULL_WORKSPACE_20261209.tar.gz` 整包（= D:\迅雷下载 两个 half 文件）、模型权重/adapter/.so/profiler trace 二进制
