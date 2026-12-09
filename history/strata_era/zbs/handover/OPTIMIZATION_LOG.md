# 优化日志（Coder390 · A100 80GB · 2026-10-21 → 10-23）

## 一、推理性能
| 实验 | 结果 | 处置 |
|---|---|---|
| 基线（无投机，30K） | decode 52 tok/s | — |
| + DFlash2 n=6 / block=6 | decode 93.6（30K） | ✅ 采纳 |
| + `--num-continuous-decode-steps 4` | C16 159.6 → **212**（+32%），单路 +12% | ✅ 采纳 |
| 线程数 207 → 23（OMP=4 等） | decode +11% | ✅ 采纳 |
| `nice +10`（jupyter/code-server） | 抖动下降 | ✅ 采纳 |
| n=7 投机 | C1 −13% | ❌ 回滚 |
| `--enable-two-batch-overlap` | 单卡非 EP 报错 | ❌ 不可用 |
| `--schedule-conservativeness 0.6` | 20K 预填 OOM | ❌ 回滚 |
| chunk 12288 / 16384 / max-prefill 16384 | OOM 或无收益 | ❌ 回滚 |
| `--stream-interval 2` / `schedule-policy lpm` | 无收益 | ❌ 回滚 |
| `--linear-attn-backend flashinfer` | 与 extra_buffer 冲突 | ❌ 不可用 |
| `--enable-linear-replayssm-spec` | 要求 KDA 模型 | ❌ 不可用 |

## 二、量化档位（决定性结论）
| 档位 | 大小 | C1 decode | 20K 冷首字 | C16 总吞吐 |
|---|---|---|---|---|
| BF16 | 51.8 GiB | — | — | — |
| **W8A8 int8** | **31.4 GiB** | **133** | **3.39 s** | **212** |
| W4A16 marlin | 19.2 GiB | 146（+10%） | **6.36 s（+88%）** | **111（−48%）** |

W4A16 的调试过程：marlin 报 `size_n=96 不能被 tile_n_size=64 整除`，
根因是 96 个 `in_proj_a/b` 被量化（INT4 的 ignore 列表是空的，W8A8 有 357 条）。
用 BF16 分片 Range 下载（47 MB，不是 51.8 GB）补回原始张量，融合成 `in_proj_ba`（N=96），
索引与 ignore 一起修正后 marlin 能跑 —— **但预填要反量化，首字和吞吐双输 → 否决**。
**A100 结论：W8A8 是双向最优解。**

## 三、显存与并发
- KV ≈ 40 KB/token（目标 + 草稿，fp8）→ 512K 需要 ≈525K token
- `mem-fraction 0.92` + mamba `extra_buffer` + 104 slots → 池 **577,472 token**
- `0.93` 在 20K 预填时会 OOM；`0.6` 的 conservativeness 同样 OOM

## 四、网关（qapi 中转）
修掉的真实 bug：
| 问题 | 根因 | 修法 |
|---|---|---|
| `reasoning_effort: high/max/full` → 400 | 模型模板只认 xhigh/medium/low，归一化函数只接了 Anthropic 路径 | 加 `normalizeEffort`，OpenAI 路径也接 |
| `off/none` 反而拉满思考 | 未知值兜底到 xhigh，语义反向 | off/none → `enable_thinking:false` |
| system 用数组格式 → 400「System message must be at the beginning」 | 遗留的 `injectBrand` 会再插一条 system | 删除该调用（品牌由模板负责） |
| 首 token 慢时客户端断流 | SSE 头要等上游首字节才发 | 1.2 s 抢占 SSE 头 + 保活 |
| 注释型心跳被客户端忽略 | opencode/AI SDK 只认真实 chunk | 改发空 delta chunk（Anthropic 用 `event: ping`） |

新增能力：
- 等待提示：3 s → reasoning_content 注入「**自然算力计算机科技工作室**\n算力节点已收到请求，等待首 token…\n\n」，12 s → 排队文案；正文不受影响
- 优先级倾斜：`key=yulin` → priority 10，其余 0；`--disable-priority-preemption` 保证不杀别人请求
- 端点白名单（chat/completions/messages/responses/models/healthz/readyz），其余静默断连
- 日志轮转（>200 MB）
- 超长 prompt 前置 400（`-pool-guard`，防调度器卡死）

## 五、质量评测（可执行）
见 `BASELINE.md`：思考开 代码 7/8 + 推理 3/3；思考关 代码 8/8 + 推理 2/3。

## 六、未完成（服务器到期中断）
1. 客户端断开后 `POST /abort_request` 中止上游（SGLang 0.5.22 已知问题 #45842）
2. yulin 优先级的压力验证（需要 >20 并发排队场景）
3. 256K 走公网的端到端验证（Cloudflare 524 = 100 s 源站超时，已用"1.2 s 先发头"规避）
4. 安全方向自训练（CVEfixes/PrimeVul 数据管道 + GLM-5.3 蒸馏配方已在讨论中定稿）

## 2026-10-24 新机重建（第二台 A100，4 核/16GiB 配额）
- 部署 5 个新坑：Pod 内 UDP53 全封（自建 DoT 转发器修好 DNS）、WS 桥接大文件截断（改为机上编译）、
  flashinfer 缺 ninja（PATH 加 venv/bin）、prepare 脚本 exec bash 语法（改逐行解析）、TCP 7844 不通（隧道改 QUIC）
- 验收：C1 中位 **123.4**（10 条真实 prompt）、C16 **305.6**、30K 冷 **5.19s** / 热 **0.16s**、兼容性 15/15、身份 5/5
- 启动参数与基线逐项一致；唯一模型侧改动仍是 `W8A8-512k/config.json`(YaRN) 与 9KB 模板文件（9 行差异）
