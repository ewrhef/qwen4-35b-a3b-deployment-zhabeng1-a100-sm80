# 成熟实现审计：keepalive-proxy.py (v6.46, 5197 行 / 181 函数 / 40 个版本)

来源：`hasso5703/dgx-spark-qwen38:keepalive-proxy.py`
定位：SGLang/vLLM 前面的生产级网关，单文件 Python，无第三方依赖。

## 一、它解决的 26 类问题（按作者变更日志整理）

| # | 问题 | 我们不做的后果 | 我们现状 |
|---|---|---|---|
| 1 | SSE 静默期保活（Anthropic 发 `event: ping`，OpenAI 发**真实空 chunk**） | 注释行会被 opencode/AI SDK 忽略，140–180 秒断流；Claude 系解析器遇到注释 10–20 秒后死亡 | ⚠️ 只用真实空 chunk，未分方言 |
| 2 | **引擎回答前就先开流**（SGLang 要等 prefill 完才发头） | 长 prefill 期间客户端收不到任何东西 | ✅ 我们做了（1.2s 抢发头） |
| 3 | 客户端断开 → **`POST /abort_request`**（代理自己命名 rid，`x-override-rid`） | 僵尸生成跑到 max_tokens，白烧 GPU（实测一次断连=1742 行日志+3 分钟死解码） | ❌ **没有** |
| 4 | 非流式调用方离开也要停止生成 | 同上 | ❌ 没有 |
| 5 | 引擎重启期间**挂住请求**（PROXY_HOLD_*，最多 N 秒） | 引擎重启窗口内所有请求直接失败 | ❌ 没有 |
| 6 | 上游静默超 MAX_SILENCE_S → **显式 SSE error 再关流** | 客户端被"假活"欺骗 | ❌ 没有 |
| 7 | 超长 prompt 用**引擎 tokenizer** 数 + 8% 余量 + 硬上限 | 超池 prompt 把调度器卡死 | ⚠️ 我们按字节估（2.5 B/token），粗 |
| 8 | 引擎不可达 → **503 + Retry-After**，绝不误报"上下文超长" | 客户端误判 | ⚠️ 有 503 无 Retry-After |
| 9 | KV 池大小在引擎重启/读取失败时**立即失效**（不是缓存 600 秒） | 池大小是"开机抽奖"，用旧值会放行超限请求 | ❌ 没有 |
| 10 | 每条 lane 独立上限（flash 与 27B 的窗口不同） | 多引擎时会串 | — 我们单引擎 |
| 11 | **清理工具 schema 里 Python 编译不了的 `pattern`** | 一个正则让整轮会话 400 | ❌ 没有 |
| 12 | 按模板路由 reasoning effort（Qwen/Nemotron/Ornith/vLLM 各不相同） | 传错档位→400 或走错分支 | ✅ 我们做了（简化版） |
| 13 | `none`/`minimal` → `enable_thinking:false` | 传 none 反而满思考 | ✅ 我们做了 |
| 14 | 重写 body 时保持 UTF-8（不用 `\u` 转义，中文会膨胀 2–3 倍） | 请求体虚增 | — Go 里天然 UTF-8 |
| 15 | SGLang 不设上限就会崩的字段（top_logprobs、token ids、采样参数）**提前拒绝** | 引擎崩 | ❌ 没有 |
| 16 | 身份墙（API Key） | 公网裸奔 | ⚠️ 我们只有白名单 |
| 17 | 请求头/体预算、连接数上限、身体停顿检测 | 慢速攻击、内存打爆 | ❌ 没有 |
| 18 | `/health_generate` 这类会触发生成的路径要鉴权 | 无 key 可让引擎空转 | ✅ 我们白名单直接不开放 |
| 19 | 不记录内容、密钥脱敏 | 日志泄露 key | ⚠️ 部分 |
| 20 | 响应头去重（一个 Server / 一个 Date） | 客户端困惑 | ❌ |
| 21 | 引擎重定向不跟随，原样转发 | SSRF 风险 | ❌ |
| 22 | 解码状态损坏的**腐蚀绊线**（128 个标记字符） | 静默输出乱码 | ❌ |
| 23 | 图片/视频按分辨率算 token 成本 | 媒体请求超池卡死 | ❌（我们没开媒体） |
| 24 | `POST /v1/systemone` 类型化决策端点 | — | 不需要 |
| 25 | 守卫处理 body 时按 4 倍内存记账 | 大 body OOM | ❌ |
| 26 | body 没传完整（Content-Length 不足）不发出去 | 引擎收到半截 json | ❌ |

**统计：26 项里我们完整具备 3 项、部分具备 6 项、缺失 17 项。**

## 二、关键实现的硬数据（可直接抄的参数）

```python
KEEPALIVE_S      = 10      # 保活间隔
MAX_SILENCE_S    = 3600    # 上游最长静默（690K token 冷 prefill 实测 40 分钟）
OVERSIZE_MARGIN_FRAC = 0.08   # 池的 92% 给单 prompt
CHARS_PER_TOKEN_MIN  = 2.5    # 最乐观估算
KA_OPENAI = b'data: {"id":"keepalive","object":"chat.completion.chunk","created":0,"model":"keepalive","choices":[]}\n\n'
KA_ANTHROPIC = b'event: ping\ndata: {"type": "ping"}\n\n'
```

其中 `KA_OPENAI` 是**空 choices 数组**的 chunk —— 比我给客户端塞 reasoning 文本高明得多：客户端把它当合法帧渲染为空，不污染思考区。

## 三、迁移方案（建议）

```
现在：  客户端 → CF → cloudflared → qapi(Go) → SGLang
目标：  客户端 → CF → cloudflared → keepalive-proxy.py → SGLang
```

**不修改它本身**，我们的三件事用别的方式解决：

| 我们的特性 | 迁移后怎么做 | 改动量 |
|---|---|---|
| 品牌身份 | **改 chat template**（system 开头 + 结尾各一句），不再依赖中转 | 模板 2 行 |
| yulin 优先级 | 加一个小钩子：按 Authorization 注入 `priority` 字段 | ~8 行 |
| 中文错误文案 | 加错误映射表（它返回英文 detail） | ~40 行 |
| 等待提示 | **放弃**（它用空 chunk 保活，这是业界正解） | — |

## 四、需要配的环境变量（单引擎最小集）

```bash
UPSTREAM=http://127.0.0.1:8000
PROXY_BIND=127.0.0.1:18080
KEEPALIVE_S=10
MAX_SILENCE_S=3600
CHARS_PER_TOKEN_MIN=2.5
OVERSIZE_MARGIN_FRAC=0.08
PROMPT_CEILING_TOKENS=480000
PROXY_MAX_CONN=200
```

## 五、验证清单（迁移后必须全跑）

1. 兼容性矩阵 15/15
2. 品牌身份 5 场景
3. 30K 冷/热首字（≤6s / ≤0.5s）
4. C1 decode 中位 ≥115、C16 ≥210
5. **断连测试**：客户端 5 秒后断开，确认引擎 `running-req` 归零（验证 abort）
6. 超长 prompt（>池）→ 400 且调度器不卡
7. 引擎重启期间发请求 → 挂住而不是失败
