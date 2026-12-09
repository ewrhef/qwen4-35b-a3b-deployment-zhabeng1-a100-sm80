# 炸崩计划 ZHABENG1 · 基础包 ZB1_BASE_v1 —— 先读这一页

> **开源仓库版说明（2026-12-10）**：本仓库 = 基础包全量文本产出 + 迭代包 + Pod 快照 + 交接包，已脱敏；凭据、权重、二进制、原始聊天记录已移除（见 `SANITIZATION.md`）。建议先看根目录 `README.md` 了解全貌。

> 生成：2026-12-09（CST）｜生成者：项目总控 AI（AWS Quick）｜用途：任何 AI 接手本项目时第一个读的文件。

## 一句话
单卡 **A100-SXM4-80GB（sm_80）** 上部署 **Qwen4-35B-A3B + Loop2**，通过公网网关 `<GATEWAY_HOST>` 对外提供服务，目标是**速度做到这张卡的极限**。引擎、量化、kernel 都不设限，社区没实现的就自己改。

## 你是谁、你能做什么
- **总控 AI**（出方案、写代码、写迭代包）：读完全部文档，按 `PROTOCOL.md` 出下一轮迭代包。
- **执行 agent**（在 Pod 上干活）：**只执行迭代包，不自己改代码、不自己下结论**。报错和数据原样交回（见 `PROTOCOL.md`）。

> **v1.1（12/10）**：已补齐缺件、删掉无关/重复件，见 `history/supplement_v1_1/README.md`。根目录各 .md 是二手摘要，结论以 history/ 原件为准。

## 必读顺序（约 20 分钟）
1. `GOAL.md`：目标、提速手段排序、迭代路线
2. `RULES.md`：硬纪律。**OOM 一次就会整台 Pod 被重建、`/opt` 清空**，先读这个
3. `PROGRESS.md`：现在生产在跑什么、真实数字、未关闭的问题
4. `VERDICTS.md`：每个技术方向的复审结论（真死 / 测量无效 / bug 可修）。**不要相信历史报告里的“已证明有害”，以这里为准**
5. `HISTORY.md`：完整时间线和成绩账本，每个数字都标了可信度 A/B/C/D 和测量口径
6. `ENV.md`：Pod 环境、路径、恢复流程；凭据在 `ACCESS/`
7. `REQUIREMENTS.md`：用户的全部要求和偏好（原话全集在 `history/agent_records/USER_MESSAGES_VERBATIM.md`）
8. `INDEX.md`：本包目录地图

## 现在在哪（2026-12-09 18:30 CST 最后一次核实）
- 生产：SGLang 1.0.0 魔改版 + Avesed INT8 W8A8 + 额外 `fast_int8 TIER=3` + LoopUS(yhfgyyf) K=2（56 虚拟层）+ MTP(c93e) NEXTN 3/1/4，CTX 800K，C16，radix 开，确定性关。
- 真实口径（chat 接口、思考 max、30K 输入）单流约 **147 t/s**；V6 尺子测 bs1 波动在 145–229，C16 约 **1,087 t/s**。
- 用户反馈“偶尔降智”。注意：**当前 loop 不是用户在 Strata 上验证过的那份**，详见 `VERDICTS.md` 中的 V-01。

## 下一步
按 `GOAL.md` 的路线执行 **ZB1_ITER_01**：先打底座和尺子，同时拉回 Pod 上的真实源码。
