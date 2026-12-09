# GOAL —— 炸崩计划 ZHABENG1 目标与路线（v1）

## 0. 第一原则（用户原话精神）
- **速度是第一目标。** 精度问题当作工程问题来修（量化、实现 bug），不把它当成限制速度的理由。智商好不好由用户亲自用了判断，不搞做题测试。
- **引擎、量化、kernel 都不设限。** 哪个最快用哪个；社区没实现的功能就自己改出来。
- **Loop2 必须开，而且要用对的那一份**（用户在 Strata 上做过控制变量实测，loop2 明显更强）。
- **不准 OOM。** Pod 一旦 OOM 会被整机重建，代价是数小时加真金白银。
- **性能不设门槛**：每项改动都详细记录真实数字，好就留，坏就记下原因再优化。

## 1. 硬约束 / 待用户拍板项
| 项 | 状态 | 说明 |
|---|---|---|
| Loop2（K=2） | **硬约束** | 必须是用户验证过的 Strata 官方 loop（或经逐 token 对齐证明等价的移植版）。见 VERDICTS V-01 |
| 图片 + 视频多模态 | 硬约束 | 已能用 base64 inline；URL 拉图受 Pod 出网限制，见 PROGRESS |
| 并发 ≥16 | 硬约束 | 用户场景是“小型 API 服务”的体验 |
| `oom_kill=0`，anon <15GiB | 硬约束 | 主机 16GiB cgroup，无 swap |
| 上下文 / KV | **硬目标：越大越好（≥1M，能 2M 更好）** | 12/09 的 800K 是被显存逼出来的妥协（用户 12/09 晚明确）。必须靠显存杠杆（FP4 KV、PLE 去显存、Draft 瘦身）同时拿下 ≥1M + C16+ + MTP + ≥6GB 余量 |
| PLE 常驻显存 | **待拍板** | 历史要求必须常驻显存。可选方案是 PLE 放 NVMe（`--ple-offload-embedding --ple-offload-backend file`），能腾出 **20GB** 显存。【v1.1 勘误】原写“社区实测只慢约 1.5%”无出处，作废。社区实测（sglang issue #51385，GB300）：整表在 page cache 里时比 pinned 慢约 11%；表被挤出 cache 时 1K×16 输出 1,247→352 tok/s、32K×32 ITL 14→57ms。Pod 只有 16GiB 内存，装不下 20.5GB 表，按“不许掉速”基本不可行；且 file 后端要求 GPU 支持 pageable memory access（PR #48689）。ITER_01 T21 实测 BROKEN，见 PROGRESS注意：放主机内存绝对不行，16GiB 装不下 |
| 确定性推理 | 关闭 | 用户明确不开 |

## 2. 目标表（真实口径：chat 接口、**开思考**、真实文本、预热后、多次取中位数）
> **历史上所有不开思考的成绩（含 V6 的 274 / 1,455）都不能作为基线**——loop2 生产默认开思考，唯一可信基线是 12/09 思考 max 口径的 147.3。
| 指标 | 当前（A/B 级数据） | 炸崩目标 |
|---|---|---|
| 单流 decode，短上下文 | ~200（V6 尺子 145–229，波动大） | **≥ 320** |
| 单流 decode，30K 输入 + 思考 max | 147.3 | **≥ 220** |
| C16 总吞吐 | 1,087 | **≥ 2,000** |
| C32 总吞吐 | 无数据 | **≥ 3,000** |
| 8K prefill | 10.5K–13.5K tok/s | **≥ 18K** |
| 1M prefill | 177–188 s（无 MTP） | **≤ 130 s** |
| KV 池 | 800K（被迫） | **≥ 1M，冲 2M**，同时 C16 不钳并发 |
| 多轮首字（radix 命中） | 秒级，最长 70 s | **< 1 s** |
| 公网大 body 上传 | 约 10% 请求卡 20–35 s | **0 卡死** |

## 3. 提速手段（按预期收益排序，均待真机验证）
0. **为 loop2 定制草稿模型（最大杠杆，新增）**：现有草稿（官方 MTP、RadixArk DFlash2）都是在**不带 loop** 的 Qwen4 上训练的，loop2 改变了隐藏状态和输出分布，接受率被压低（Strata 时期 DFlash2 在 loop2 下 AL 2.72，官方标称 4.66；V11 MTP accept 2.65–2.80）。办法：用**定版后的 loop2 模型自己生成的数据**（思考模式、真实任务）做自蒸馏，微调 MTP 头（1 层）和/或 DFlash2 drafter（395M，训练便宜）。目标 AL ≥ 4（思考文本）。附加：n-gram/suffix 草稿与神经草稿组合，对代码、工具回显场景零成本加 AL。**前提：ITER_02 先把 loop 定版，否则草稿要重训。**
1. **投机解码**（单流最大空间）
   - 修 QSA pending ring 的 4 个 draft token 上限（V11.1 已有 `ALLOW_WIDE_DRAFT` 和 ring≥16 的补丁，但没测通），MTP draft 扫 5–8。
   - DFlash2 修通并适配 loop。社区数据：2X loop 上单流翻倍，接受长度 3.45。
   - 12/09 日志出现过 bs1 accept 3.89、318 t/s 的片段。
2. **HC 融合 kernel**：每 token 112 次 HC mix 耗时 3.35ms，占 A1 的 36%，V10 的 HC 核比 v4 慢。按 vLLM `combine_and_mix` 思路，把 combine、norm、下一层 down 融成一个核，目标 <1ms。
3. **MoE**
   - `MOE_DP4A_MAX_M` 8 和 64 做 A/B。
   - 修 M16 CUDA Graph capture 崩溃，放宽到 16/32。
   - 跑通 Triton autotune（之前输出全是 `cfg=None`）。
   - Humming 真实性能 PK。
4. **显存换并发**
   - FP4 KV 在真 FA2 上重测（可省 6.5GB）。
   - PLE 放 NVMe（待拍板，可省 20GB）。
   - mamba 槽按每请求 5 个配足。
   - 目标：C32/C48，并让 1M+MTP 不再贴着上限跑。
5. **Prefill**：Triton autotune；chunk 策略；1M 下 `pack_qsa_prefill_kv` 整段重打包改走 paged prefill。
6. **网关和网络**
   - radix 前缀稳定性：QAPI 改写历史导致命中率为 0。
   - `effort:none` 返回 400 的 bug。
   - 8–10 次 JSON 解析合并成一次。
   - CF 连接器全在洛杉矶，大 body 跨洋上传会假死，应建香港或国内反代。
   - body 读空闲超时；推动客户端开 gzip。
7. **引擎对比（限时）**：vLLM 有现成 loop 插件、Ampere INT8 路线、FP8 KV PR #60602，同口径测，快就换。

## 4. 迭代路线（每轮一个 ITER 包）
| 轮 | 主题 | 产出 |
|---|---|---|
| ITER_01 | 底座和尺子：完整快照 `/data` 并演练恢复；全程守护脚本；真实口径测速脚本；KL 漂移检查脚本；**拉回 Pod 上的真实源码和运行参数**；零代码 A/B（MAX_M、mamba、radix、TIER 0/1/2/3、draft 4） | 可信基线，给后续补丁提供真实代码 |
| ITER_02 | Loop 定版：Strata 官方 loop 移植到 SGLang，逐 token 和 KL 对齐 Strata | 用户验证过的 loop2 上线 |
| ITER_03 | 投机解码：wide draft、DFlash2 适配 loop | 单流大幅提升 |
| ITER_04 | HC 融合 kernel | 单流和并发同时提升 |
| ITER_05 | MoE：M16/M32 capture、autotune、Humming | C16、prefill |
| ITER_06 | 显存换并发：FP4 KV、PLE NVMe | C32/C48、1M 余量 |
| ITER_07 | prefill 和 1M | 8K、1M |
| ITER_08 | 网关、网络、vLLM 对比 | 首字延迟、公网稳定性 |

顺序可以根据每轮实测结果调整，调整写进 `PROGRESS.md`。
