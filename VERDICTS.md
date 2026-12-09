# VERDICTS —— 技术方向复审（总控 AI 独立判定，v1）

> 规则：判定某方向“真死”只认 **A 级证据**（原始日志在、口径清楚、无实现 bug 嫌疑）。历史报告中执行 agent 写下的“有害”“跑不通”“淘汰”等字样，**不能直接当结论用**。
> 状态：**真死** / **测量无效**（没测对，要重测）/ **bug 可修** / **成立**（证据可信）/ **待测**

| ID | 方向 | 历史结论 | 复审判定 | 依据与下一步 |
|---|---|---|---|---|
| V-01 | **Loop adapter 选型** | 生产一直用 yhfgyyf LoopUS | **问题项** | 1. 用户验证有效的是 Strata 时期的 `strata-engine/Qwen4-35B-A3B-Strata/Qwen4-35B-A3B-Loop.safetensors`（147,355,424 B，sha256 `072faae7…10b7f2`），配置为 `dual_coda`、`--loop-coda universal`，思考 token 上开 loop 对比解码（`cd_thinking`）。2. 切到 SGLang 时 agent 换成了 `yhfgyyf/loop-Qwen4-35B-A3B-FP8`：r=16 的 LoRA 以 scale 2.0 合并进权重，作者推荐 K=3，项目跑 K=2；按其模型卡，K=3 总分只比原版高 0.15pp，合并 LoRA 后 BeyondAIME 从 23% 掉到 14%。3. 两者从未同口径对比过。**ITER_02 的任务：移植 Strata 官方 loop。** |
| V-02 | `fast_int8 TIER=3` 额外 INT8 | 被当作提速主力保留 | **嫌疑项，待测** | lm_head、所有 attention/GDN 投影、shared expert 都按行做对称取整 INT8，没有校准；LoRA 合并到 INT8 时还要反量化再重量化。loop 让这些层每个 token 多跑一遍，误差会被放大。用户感觉到的“降智”首要嫌疑在这里。**ITER_01 跑 TIER 0/1/2/3 的速度 + KL 对比。** |
| V-03 | V6 成绩 A2 246.7–274 / C16 1,415.9–1,455.7 | “历史最佳” | **口径无效（D 级）** | `perf_probe2.py`：走裸 `/generate`，**不经 chat template、不开思考**（用户 12/09 晚确认：V6 没开思考，不算数）；输入是连续 token id 合成串；按固定 159 token 计算速度、不查真实 `completion_tokens`。12/09 用同一把尺子复测只有 208–212 / 1,108–1,126。真实口径（chat、思考 max、30K）只有 147。**V6 不能再当目标基线。** |
| V-04 | “V6 复现不了是因为 venv 不全” | 执行 agent 的解释 | **存疑（C）** | 没有对照实验，用户也认为环境影响没那么大。V-03 的尺子问题更能解释这个落差。 |
| V-05 | FP4 KV | “16.7 t/s，淘汰” | **测量无效** | 那次跑在 SDPA shim 上，不是真 FA2；装上真 FA2 后从未启动过 FP4；`scale_mode=0`、`gscale=1.0` 是硬编码，也没做对拍。可省 6.5GB 显存。**ITER_06 重测。** |
| V-06 | DFlash2 | “A100 上跑不了” | **bug 可修** | 阻塞点是代码问题：①QSA `_require_chain_speculation()` 要求 draft ≤ compress_ratio(4)；②loop 下 `qwen3_vl.py` target aux 解包报 `too many values to unpack`。社区 SargeDev 在 2X loop 上的数据是单流 20.1→39.9 t/s、AL 3.45。Strata 时期 DFlash2 质量 11/16：投机解码在数学上无损，输出变差说明实现有 bug，不能说明方法有害。**ITER_03。** |
| V-07 | DRAFT>4 被 QSA 拒绝 | “QSA 上限” | **bug 可修** | `patch_ring_v10.py` 已把 ring 扩到 ≥16，V11.1 也加了 `ALLOW_WIDE_DRAFT`，但从没测通。**ITER_03。** |
| V-08 | Humming | “冒烟必失败” | **工具链问题，待测** | 失败原因是 `get_exec()` 没初始化、0.1.20 的 `gemm_type` 接口不兼容，从没跑到性能 PK。唯一硬伤是不支持 batch-invariant，而确定性已关，这条不再构成阻碍。**ITER_05。** |
| V-09 | C16 掉到 284 / 580 / 584 | 原因不明 | **成立（A）：配置错误** | V11.1 日志：`MAMBA=24` 时 loop2 每个请求占 5 个槽，并发被钳到 4，日志有 `capped to`；mamba=16 时钳到 3。已在 12/09 改为 80 槽，C16 回到 1,087。`MOE_DP4A_MAX_M=64` 对比 8 仍待 A/B。 |
| V-10 | M16 MoE 快路径 | “capture 崩溃，回退到 ≤8” | **bug 可修** | 报错是 `fused_gate_sigmoid_mul_add` 形状不匹配；单核测试 M16/M32 都通过，cos≈0.99998。**ITER_05。** |
| V-11 | Triton MoE autotune | — | **从未跑通** | 输出全是 `cfg=None`、`best=1e18`。8K prefill 的 MFU 只有约 20%。**ITER_05/07。** |
| V-12 | HC INT8 | 质量 5/16 | **真死（A）** | 端到端测过，工具调用崩坏，有 `quality` 日志。永久关闭，HC 只做 BF16 或 FP8 存储（FP8 未测）。 |
| V-13 | W4A8 / INT4 专家 | “只省显存不省时间” | **当时成立，待复测** | 当时 decode 卡在发射延迟上。HC 和 MoE 延迟修好后，W4 可能转为速度收益；且 12/09 有日志显示 bs1 估算读带宽 1,925 GB/s（引擎估值），说明单流可能已接近带宽上限，减字节会重新变得有价值。 |
| V-14 | 确定性推理 | “慢 4 倍” | **关闭（用户决定）** | batch-invariant 已被 NOOP 掉，开关本身代价很小，但用户不要。 |
| V-15 | Radix 缓存 | “开了也没用” | **QAPI bug** | 命中率为 0，原因是 QAPI 在历史前缀里注入/改写内容（notice pad、normalize 等）。**ITER_08 修。** |
| V-16 | Strata 引擎 loop + batch | 不支持 | **成立（A）** | 官方文档明确 `--loop-adapter` 下 `--batch` 停用；绕过后多槽输出不一致，根因是 batch 路径下各槽的 loop workspace 不独立。Strata 单槽可以用来做 loop 的金标准参考。 |
| V-17 | vLLM | 未系统测 | **待测** | 有社区 loop 插件（sliderforthewin、SargeDev）和 Ampere INT8 路线（Beling86）；默认 PLE 放主机 pinned 内存，16GiB 装不下，需要 `disk_offload` 或改造。**ITER_08 限时对比。** |
| V-18 | `fp8_e5m2` KV | 一直在用 | **待测** | 尾数只有 2 位。可与 BF16 KV 做 KL 对比；QSA KV 只占单步读取量的约 0.5%，换精度对速度影响小。 |
| V-19 | parser `qwen3`/`qwen3_coder` | 生产在用 | **待测** | SGLang 官方 Qwen4 recipe 用 `qwen4`。之前 no-think 15/16 的残留问题可能与此有关。 |
| V-20 | 公网“偶发报错” | 执行 agent 判断为“客户端问题” | **成立（A）：网络路径** | 12 条 CF 连接器全落在 LAX，候选 IP 50/50 都在 174–185ms；大 body 跨洋上传偶发卡 20–35s，约占 10%。客户端 gzip 计数为 0。**ITER_08：香港/国内反代 + body 空闲超时。** |
| V-21 | **草稿模型在 loop2 下接受率低** | 被当成“loop 的代价”接受 | **成立（A/B），可解** | 所有现成草稿（官方 MTP 含 c93e、RadixArk DFlash2）都训练在不带 loop 的 Qwen4 上。证据：Strata loop2 下 DFlash2 AL 2.72（官方 4.66）；V11 MTP accept 2.65–2.80；12/09 单样本 3.89（短文本）。这是 loop2 单流速度的头号瓶颈。**解法：loop 定版后，用 loop2 自产数据自蒸馏微调 MTP 头 / DFlash2 drafter**（GOAL §3 第 0 项）。训练需要独占 GPU 数小时或另租卡，计划在 ITER_03 前评估。 |


## v1.2 更新（12/10）
| ID | 方向 | 新判定 | 依据 |
|---|---|---|---|
| V-05 / PLE | PLE 放 NVMe | **bug 可修（已修，待实测是否掉速）** | 属性 88=1；卡在 tl.float8e4nv（sm_80 不支持），plefp8 改 uint8 位解码 |
| V-07 | DRAFT>4 | **bug 可修（已移植闸门，待实测）** | 生产 backend 缺 V11.1 的 wide-draft 闸门 |
| V-22 | QSA pending ring | **生产 bug（已修）** | backend 4 个调用点按 4 步长，pool/metadata/indexer/graph 按 16 |
| V-23 | QSA decode 走 Triton | **成立（WIN）** | c1 +22%、C16 +34% |
| V-24 | 树形草稿 topk=2 | **真死** | QSA target verify 与 replayssm 都只支持链式 |
| V-25 | 测量噪声 | **成立** | 同配置 c1 ±10%、C16 ±5%，1% 阈值无效，已按噪声定阈值 |
