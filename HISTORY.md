# HISTORY —— 时间线与成绩账本（v1）

> 可信度：**A** 原始日志在，口径清楚 ｜ **B** 有报告和路径，但原始日志丢了或没核对 ｜ **C** 口径有缺陷或属二手转述 ｜ **D** 已证实无效
> 口径缩写：`syn` 合成 token 输入 ｜ `real` 真实文本 ｜ `think` 开思考 ｜ `gen` 裸 `/generate` 接口 ｜ `chat` `/v1/chat/completions` 接口 ｜ `shim` 假 FA2（SDPA 替身）

## 一、时间线
| 时间（CST） | 阶段 | 关键事件 |
|---|---|---|
| ~10 月 – 12/04 | 前史 | 同一开发机上部署过其他模型（Qwen3.8 等，见 `history/strata_era/zbs/handover/`） |
| 12/04–12/06 | **Strata 时期**（VPS 上的 DeepSeek harness agent） | 跑 Unsloth UD-Q4_K_XL GGUF + Strata 0.1.74，**Strata 官方 loop adapter**，`dual_coda`。单槽 loop2 + MTP spec3 + 1M + int8 KV。**用户在这个阶段实测：loop2 明显更强**。DFlash2 移植后质量掉到 11/16 并回滚；batch+loop 输出不一致；用户放弃 Strata |
| 12/06 晚 | 交接 | 全量 handoff 包交给豆包 agent。约束定为：“不碰 Strata、不再下载 GGUF 线” |
| 12/06–12/07 | **SGLang Day1 → v4** | Avesed INT8 W8A8 + LoopUS(yhfgyyf) K=2 → 56 虚拟层；MoE 静态 tile；确定性修复；多模态修复（补 chat_template） |
| 12/07 | R2/R3/R4 → **v6**（R6） | dp4a MoE、fast_int8 原地量化、QSA topk、1M+MTP 同时跑通 |
| 12/07 晚 | v7 / FINAL_SPRINT | “强 AI”的 7 大发现；HC INT8 掉到 5/16；成绩全在 shim 上测，后来作废 |
| 12/08 | V8/V9 → V10 系列 | V9 boot1b 容器重置后漏装 loop；V10/V10.1/V10.3（1M 187.7s）；**OOM 后 Pod 整机重建** |
| 12/08 晚 | **V11 / V11.1**（DeepSeek 或 ERNIE 执行，GLM-5.4 指挥） | Humming 接入失败并回退；`MAMBA=24` 把并发钳到 4 |
| 12/09 | V6best → V6-exact → c93e MTP → `v6c16_r800k_m80` | QAPI 429 泄漏修复；改用 c93e MTP 头；按思考 max 口径重测得 147；800K + mamba 80 + radix + 关确定性；C16 1,087；定位到 CF 全走 LAX |
| 12/09 晚 | **ZHABENG1 启动** | 总控 AI 接管，生成本基础包 |

## 二、成绩账本
### Strata 时期（UD-Q4_K_XL，单槽）
| 配置 | prefill | decode | 等级 | 来源 |
|---|---|---|---|---|
| 180K Loop2 MTP spec3 | 3,091 tok/s | 81.9 t/s | A | `history/strata_era/zbs/本会话主文档.md` F.18.146 以后；`ab_*.out` |
| 180K Loop1 | 4,600 | 128.8 | A | 同上 |
| 1M Loop2 | 2,201.8 | 58.4 | A | F.18.147 |
| 短上下文 Loop2 decode | — | 185–192 | B | 主文档 |
| 180K Loop2 + DFlash2 | — | 92.1（AL 2.72） | A | F.18.159；质量 11/16 |
| 质量门 | 14/16 | | B | |

### SGLang 时期
| 版本 | 指标 | 数值 | 口径 | 等级 | 来源 |
|---|---|---|---|---|---|
| Day1 | A1 / C16 | 75.2 / 265.4，加 tile 后 763 | gen syn | B | `bundle_baseline/docs` |
| v4 | A1 / C16（确定性） / 8K | 77.2 / 693.7 / 12,151 | gen syn | B | `Qwen4-35B-A3B_单卡A100_最完美部署方案.md` |
| v4 | MTP bs1 / C16 | 189.2 / 866.9（KV 只有 59 万） | gen syn | B | 同上 |
| R2–R4 | A1 / C16 / 1M（无 MTP） | 122.1 / 924.8 / 233.65s | gen syn | B | 强 AI 转述（用户消息 U074） |
| **v6** | A2 / C16 | 246.7–274.0 / 1,415.9–1,455.7 | gen syn，**固定按 159 token 计算** | **C** | `delta_stage/logs/perf_mtp1m_*.out`，见 VERDICTS V-03 |
| v6 | 1M + MTP | 263.51s（3,795 tok/s） | 精确 input_ids | A | `prefill1m_fp8pack.out` |
| v6 | 确定性四档 | 0/0 | | A | `det_final_fp8_c*.json` |
| v7 | A1 / A2 / C16 / 8K | 161 / 224.5 / 899 / 12,430 | **shim** | **D** | `DELTA_V9_FINAL.../Qwen4_A100_v7_FINAL.md` |
| v7 | FP4 KV A2 | 16.7 | **shim** | **D** | 同上 |
| V9 boot1b | — | 漏装 loop，主模型 69.8GB | — | D（不算 loop2 成绩） | MISSION_BRIEF_V10 |
| V9 boot1b | QSA（真 FA2） | 14 层 0.18ms/轮 | profiler | B | 同上 |
| V10.1 | A1（无 MTP） / C16（无 MTP） / 8K / 1M | 109.4 / 580.7 / 12,831 / 177.2s | gen syn | B | `history/v10_1_findings` |
| V10.1 | HC mix | 每 token 3.35ms（36%） | kernel bench | A | 同上 |
| V10.3 | 1M / A1 syn / A1 中文 / C16 | 187.7s / 246.2 / 149.3 / 584.4 | 混合 | B（日志随 /opt 丢失） | TASK_ANCHOR §2.6 |
| **V11.1** | C1 / C4 / C8 / C16（无 MTP） | 108 / 272 / 278 / 284（**被钳到 4 并发**） | client batch | A | `history/V11_FINAL_DELIVERY/logs/bench_v11_1_nomtp.json` |
| V11.1 | 8K / 1M（无 MTP） | ~10.5K / 187.49s | wall | A | 同上 |
| V11.1 | MTP 单流 | 170–183，accept 2.65–2.80 | 服务日志 | B | FINAL_SUMMARY |
| 12/09 V6-exact | A2 / C16（V6 尺子） | 208–212 / 1,108–1,126 | gen syn | B | `V6_EXACT_PRODUCTION_20261209.md` |
| 12/09 c93e | 30K + 思考 max 单流 | 直连 147.3，QAPI 143.8；draft3 147.1；draft2 124.7 | **chat real think** | **A** | 主 agent 记录 L7922–L7940 |
| 12/09 c8radix | bs1 / C8 / QAPI 30K 思考 | 199–204 / 372.9 / 116.7（TTFT 2.64s） | 混合 | B | L8376 |
| **12/09 最终生产** | bs1（V6 尺子） / C16 | 145–229（波动大） / 1,086.7 | gen syn | A | L8432 |
| 12/09 最终生产 | 某次 decode 日志 | bs1 318 t/s，accept 3.89，估算读带宽 1,925 GB/s | 服务日志 | A（单样本） | L8423 |

## 三、事故账
- **OOM 10 次以上**。第 9 次是全核编译超出 16GiB cgroup，第 10 次是多线程加载分片。12/08 在 1M+MTP、余量只剩约 1.2GB 的实例上跑全量并发压测，**整机重建，`/opt` 全丢**。
- 测量事故：shim 假 FA2；乱码输入导致接受长度失真；按固定 159 token 计算速度；首次请求混入 JIT 编译；并发测试把 prefill 算进去；不开思考的裸 `/generate`。
- 配置事故：漏跑 `apply_loopus_port.py`；mamba 槽不足导致并发被钳；`k2r.sh` 被改成强制 loop2；shard9 链接到新的 MTP 头。
- 网关事故：bodyLim 泄漏导致永久 429（已修）；`effort:none` 转 400（未修）；CF 全走 LAX（未修）。
