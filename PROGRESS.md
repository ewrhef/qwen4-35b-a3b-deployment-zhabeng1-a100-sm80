# PROGRESS —— 当前状态（每轮迭代结束后更新）

## 最后更新：2026-12-09 21:00 CST（ZB1_BASE_v1 生成，尚未执行任何 ITER）

## 1. 生产现状（最后一次核实：12/09 10:32 UTC，即 18:32 CST，来自主 agent 记录 L8419–L8465）
| 项 | 值 |
|---|---|
| 引擎 | SGLang 1.0.0 魔改版（V11.1 底座 + V6 补丁覆盖），PID 45712，`127.0.0.1:30000` |
| 启动脚本 | `/opt/sglang_a100/serve_v6_c16_loop2.sh` → `k2r.sh`（副本在 `code/QAPI_V6_LOOP2_FINAL_20261209.tar.gz` 的 `pod/` 下） |
| 模型 | `/opt/models/qwen4-int8-loop2`（Avesed INT8 W8A8，56 虚拟层），其中 shard9 链接到 c93e 新 MTP 头 |
| Loop | `SGLANG_QWEN4_LOOP_K=2`，`/opt/sglang-loopus/adapter/loopus_adapter.pt`（yhfgyyf，131,738,915 B），LoRA 合并 scale 2.0 |
| 额外量化 | `QWEN4_FAST_INT8_TIER=3` |
| 关键参数 | CTX 800,000，MF 0.96，KV fp8_e5m2，MRR 16，mamba 80（bf16），CPP/MPT 4096，NEXTN 3/1/4，replayssm 16，radix 开，确定性关，`--no-ple-offload-embedding`，parser qwen3/qwen3_coder |
| 显存 | available 约 3.5GB |
| QAPI | `/data/qapi/qapi_zh`（leakfix 版，sha `81b968bf…4ea5`），PID 46692，`-context-length 800000 -max-slots 16 -gzip-sse on -default-effort high` |
| 隧道 | qapi 连接器 h2×5 + quic×7（全落 LAX）；控制隧道 `1932ed98…` 提供 `<GATEWAY_HOST>` 的 SSH |
| 实测 | V6 尺子：bs1 145–229、C16 1,086.7；真实口径（30K、思考 max）约 147 |

> 用户说“项目结束、关掉 agent”之后，Pod 是否还在跑不确定。**ITER_01 第一步先只读核实。**

## 2. 未关闭的问题
1. 降智：嫌疑是 loop adapter 不对（V-01）和 TIER=3 量化（V-02）。
2. 速度离目标远，见 GOAL 第 2 节。
3. QAPI：`effort:none` 被转成 `enable_thinking=False` 后仍带 `reasoning_effort=low`，上游返回 400，客户端看到 `empty_model_response`。
4. QAPI：前缀注入导致 radix 命中率为 0。
5. 公网：CF 连接器全在 LAX，大 body 上传卡顿约占 10%；客户端没开 gzip。
6. 图片 URL：Pod 出网受限，引擎拉图超时只有约 3s，外链图片会 400（base64 正常）。
7. 模型名 `qwen4-35b-a3b-ud-q4_k_xl-loop2` 与实际模型不符（沿用了 Strata 时期的名字）。
8. `/data` 快照是 V10 原始版，**不含当前生产代码**；没有经过演练、确认可用的恢复流程。
9. 用户提到的 30K 输入下首字 70 秒（ZCode），根因未定位：radix 不命中加上跨洋上传。

## 3. 迭代记录
| ITER | 日期 | 结果摘要 | 回执包 |
|---|---|---|---|
| — | — | 尚未开始 | — |


## 待定（用户 12/10）
| 项 | 状态 | 前提 |
|---|---|---|
| MTP / DFlash2 自蒸馏（loop2 自产数据微调草稿） | 待定 | 独占 GPU 数小时，停生产或另租卡；loop 定版后再训，否则要重训 |
| Strata 官方 loop adapter 移植到 SGLang | 待定 | 需从 hf-mirror 下载 Loop.safetensors（147MB）；需临时恢复 Strata 单槽做逐 token/KL 金标准对照，期间停生产 |


## ITER_01 中途结论（12/10 04:40，总控据取证包 zb12_evidence 写；最终数字以执行 agent 的结果包为准）
- 真实口径基线（chat、开思考）：单流 160–180 t/s、C16 约 780 t/s、8K prefill 约 7.4K tok/s；同配置复测噪声 c1 ±10%、C16 ±5%
- **qsatriton**（QSA decode 走 Triton）：c1 +22%、C16 +34%，质量不变 → 最大赢家
- **生产 bug 已修**：QSA pending ring 步长不一致（zb12ring）
- PLE 放 NVMe：硬件支持（属性 88=1/HMM），卡点是 gather kernel 的 fp8e4nv → plefp8 补丁；PLE 离显存后 avail 3.5→24GB
- 降智不是 TIER=3；树形草稿判死；HC INT8 永久关；HC v2 更慢不上线；parser 只能 qwen3
- QAPI Go 优化版已上线（大请求体错误 8→0，effort:none 修复）
- 交接：`ZB1_ITER_01/FINAL_HANDOFF_1_2.md`（执行 agent 自行收尾的规则）
