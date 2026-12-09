# 调研索引（2026-11-04）

> 本项目所有模型/引擎/硬件调研的入口。每份都有来源；数字分「实测 / 官方 / 推算」三类。

## 按用途找

| 我想知道 | 看这份 |
|---|---|
| 现在到底什么状态、下一步做什么 | [../HANDOVER_2026-11-04.md](../HANDOVER_2026-11-04.md) |
| 重建生产（命令级） | [../RECOVERY_NOW.md](../RECOVERY_NOW.md) + [../backup-2026-10-31/](../backup-2026-10-31/) |
| Clover-35B-A3B 能不能在 A100 上跑快 | [CLOVER_35B_A3B.md](CLOVER_35B_A3B.md) |
| K2-Horizon 36B 值不值得 | [K2_HORIZON_MOVA_36B_A4B.md](K2_HORIZON_MOVA_36B_A4B.md) |
| Ornith-1.5 值不值得、怎么跑最快 | [ORNITH_1_5.md](ORNITH_1_5.md) |
| 三个模型横向 + 和 coder390 比 | [K2_VS_ORNITH.md](K2_VS_ORNITH.md) |
| A100 单卡能玩什么模型 | [A100_80G_MODEL_SURVEY.md](A100_80G_MODEL_SURVEY.md) |
| 自部署的公式/术语/实验方法 | [DEPLOYMENT_MASTER.md](DEPLOYMENT_MASTER.md) |
| 最深的两份原始调研 | [K2_DEEP_REPORT.md](K2_DEEP_REPORT.md) / [ORNITH_DEEP_REPORT.md](ORNITH_DEEP_REPORT.md) |

## 四份核心结论（一句话版）

**Clover-35B-A3B（DiffuSpace，扩散）**：不是自回归；128K；Apache-2.0。SGLang/llama.cpp 的 PR 都没合并；A100 上的速度**全是推算**（BF16 170–250、Q4 400–900），未实测。⚠️ **11-04 复核**：交接文档里「53 → 242、同卡、引擎差 4–5 倍」在四份调研中查无出处，且 242 的机器是 PRO 6000 而非 A100 —— 见 [TAKEOVER_2026-11-04.md](../TAKEOVER_2026-11-04.md) §2.1。

**K2-Horizon-MoVA-36B-A4B（MBZUAI/LLM360）**：37.44B 存储 / **5.95B 激活**（不是 4B）；512K 原生；KV 192 KiB/token → 512K 要 96 GiB；三引擎全原生；A100 单卡只能 FP8(48.4GB) 或 INT4(21.8GB)；官方分数被独立测试质疑，AA 未收录。

**Ornith-1.5-35B-A3B（ornith-ai/DeepReinforce）**：35.82B/3.37B，qwen3_5_moe，262K，自带 MTP；三引擎全原生；**2×A100 + SGLang + DFlash 实测 470 tok/s**；但首发 MTP 头是坏的、第三方 MMLU 只 60.0。

**coder390（现有生产）**：dense 27.8B + GDN，INT4 + DFlash b12，**212.5 tok/s（实测）**，512K，池 738,240。仍是唯一有本项目长期实测的模型。

## 跨文档的四条硬结论

1. ~~**A100 的瓶颈是引擎，不是卡**~~ ⚠️ **已撤回（11-04 复核）**：原证据是「同卡 53 → 242」，但 53 与 242 并非同一张卡（242 在 PRO 6000 上），且 242 在任何调研文档里都无出处。降级为**待验假设**。
2. **投机解码是最大杠杆**：Ornith 在 2×A100 上 202.5 → 470.2（2.32×）。
3. **512K 在单张 A100 上不成立**（K2 需 96 GiB KV；coder390 靠 GDN 才压到 32KB/token）。
4. **官方分数要打折**：K2 被独立测试质疑长上下文与编码；Ornith 第三方 MMLU 掉 20 分；两家都没有 LICENSE 文件。

## 状态

| 文档 | 行数 | 状态 |
|---|---|---|
| CLOVER_35B_A3B.md | 149 | 定稿（含 3 轮修正） |
| K2_HORIZON_MOVA_36B_A4B.md | 174 | 定稿（含深挖修正） |
| ORNITH_1_5.md | 172 | 定稿（含深挖修正） |
| K2_VS_ORNITH.md | 132 | 定稿（含 coder390 对比） |
| K2_DEEP_REPORT.md | 554 | 调研员原始报告，未删改 |
| ORNITH_DEEP_REPORT.md | 398 | 调研员原始报告，未删改 |

## 未覆盖

- 三家官方技术报告（K2/Ornith 均未发布，Clover 只有博客）。
- Reddit/HN 原文（被拦）。
- 任何 A100 实机数据（本机无 GPU）。
