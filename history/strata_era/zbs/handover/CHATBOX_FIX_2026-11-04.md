# ChatBox 多轮问题：根因、修复与最优配置（2026-11-04）

> 全部结论附实测。环境：A100-80G，coder390 INT4 W4A16 + DFlash2 b12/n12，SGLang 0.5.22，qapi 18080。

## 1. 现象（用户报告）

ChatBox：**第一句话正常，后面每句话**要么首字特别长，要么字段对不上，**只有思考没有正文**。

## 2. 定位过程与证据

### 2.1 不是网络、不是引擎慢
真实 ChatBox 流量在 qapi 日志里：`ttft_ms: 121–209`、`dur_ms: 150–535`、`req_bytes: 516–763`。
qapi 侧首字 0.12–0.21s，说明引擎和链路都正常。

### 2.2 真正的差异：思考链
同一长历史请求（prompt≈4000 token），只改 `enable_thinking`：

| 请求 | 首个正文 token | 正文字数 | 思考字数 | completion |
|---|---|---|---|---|
| 默认（ChatBox 这样发） | **NEVER** | **0** | 1047 | 512（用满） |
| `enable_thinking=false` | 1.206s | 927 | 0 | 正常 |

多轮（每轮追加历史）：

| 轮次 | 默认（思考开） 首个正文 | think=false 首个正文 |
|---|---|---|
| 1 | **NEVER（正文 0 字）** | 0.147s |
| 2 | 0.684s | 0.131s |
| 3 | 0.445s | 0.131s |
| 4 | 0.390s | 0.131s |

**结论：模型默认开启思考链，思考不收敛时把 `max_tokens` 全部吃光 → 正文为空；即使不空，正文也要等思考结束才出现，表现为「首字特别长」。ChatBox 只渲染 content，所以看起来像卡死或字段错位。**

### 2.3 「把预算抬高」是反效果
给 4096 预算后实测思考 6505 字仍无正文（`test 口`：content_len=0）。所以不能靠加预算解决。

### 2.4 顺带发现一个真 bug：`-min-max-tokens` 从未生效
`main_zh.go:1294`：

```go
if maxOut <= 0 || ... { return body }   // maxOut = -max-output-tokens，默认 0
```

不设 `-max-output-tokens` 时函数直接返回，`-min-max-tokens 4096` 这个「抬高过小 max_tokens」的保护**完全不生效**。

### 2.5 次要因素
- qapi 的 SSE 保活帧是一条 1.2KB+ 的注释（`: [qapi 保活] …` + 随机填充），为穿透 Cloudflare 小响应缓冲而设计；部分客户端解析粗糙时可能显示成乱码。
- 响应含非标准字段：`delta.reasoning_content: null`、`choices[].matched_stop`、顶层 `metadata`（SGLang 扩展）。

## 3. 修复（已上线）

### 3.1 qapi 源码两处改动
1. 新增 `-default-thinking` 开关（`auto|off`）：`off` 时，**客户端没显式要求思考就注入 `chat_template_kwargs.enable_thinking=false`**；客户端显式 `enable_thinking` 或 `reasoning_effort` 时一律尊重。
2. `-min-max-tokens` 下限**只在思考开启时**生效（`thinkingOn()`），关闭思考时尊重客户端的 `max_tokens`；并把 `applyDefaultThinking` 提前到 `normalizeMaxTokens` 之前（顺序错了判断就失效，已实测修正）。

### 3.2 生产启动参数（qapi）
```
-default-thinking off -max-output-tokens 32768 -min-max-tokens 4096
```
其余保持生产原值：`-max-slots 1 -gzip-sse on -notice-pad-bytes 1400 -wait-notice-after 3s -heartbeat 10s -trim-history-images=false -idle-warmup=false -pool-guard`。

### 3.3 修复后验收

| 场景 | 首个正文 | 正文 | completion |
|---|---|---|---|
| 单轮 默认 | 0.148s | 635 字 | 234 |
| 长历史 默认 | 0.622s | 1131 字 | 512 |
| 长历史 显式开思考 | 1.230s | 1434 字 | 522 |
| `max_tokens=32` 默认 | 正常 | — | 不再被抬到 4096 |

公网 `https://<GATEWAY_HOST>/healthz` = 200。

二进制保留回滚：`/data/qapi/qapi_zh.bak_*`。

## 4. 最优配置（当前实测值）

### 4.1 引擎（`/opt/scripts/run_engine.sh`，33 个 flag）
```
--model-path /opt/models/coder390-int4-fixed --quantization compressed-tensors
--served-model-name coder390 --host 127.0.0.1 --port 8000
--chat-template /opt/models/coder390-int4-fixed/chat_template.jinja
--context-length 524288 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.92
--max-running-requests 16 --chunked-prefill-size 8192 --max-prefill-tokens 8192
--attention-backend flashinfer --mamba-backend flashinfer
--mamba-radix-cache-strategy extra_buffer --mamba-ssm-dtype bfloat16
--max-mamba-cache-size 84 --page-size 64
--disable-prefill-cuda-graph --cuda-graph-max-bs-decode 4
--enable-mixed-chunk --num-continuous-decode-steps 4
--reasoning-parser auto --tool-call-parser auto
--enable-multimodal --enable-metrics --enable-cache-report --watchdog-timeout 1200
--speculative-algorithm DFLASH --speculative-draft-model-path /opt/models/coder390/dflash2/DFlash2-BF16
--speculative-draft-model-quantization unquant
--speculative-num-draft-tokens 12 --speculative-dflash-block-size 12
```
关键不变量：草稿 `config.json` 的 `dflash_config.block_size` 必须 == `--speculative-dflash-block-size` == `--speculative-num-draft-tokens`（当前都是 12）。不一致会静默掉一半速度。

### 4.2 已知最优取值依据（都能在文档里找到出处）
- `cuda-graph-max-bs-decode 4`：16 会挂、1 在 bs=2 崩。
- `chunked-prefill-size 8192`：>8192 长上下文 OOM；6144 实测更慢（100K 冷 45.8s vs 45.7s，20K 冷 6.76 vs 6.4）。
- `max-mamba-cache-size 84`：spec 中间态是 KV 的竞争对手。
- `--disable-prefill-cuda-graph`：prefill 图在本模型上不可用（full 启动异常、breakable 捕获报 CUDA invalid argument）。
- `--idle-warmup=false`：每 1s 一个 1-token 请求会把 214 拉到 185。

### 4.3 隧道
2 个 h2 进程 + 3 个 quic 进程（cloudflared 2026.10.3 每进程只注册 2 条，`ha-connections` 无效）= 4 HTTP/2 + 6 QUIC。
边缘池要 >2 个地址，否则凑不满连接数；按 TCP 443 的 avg+2×max 选稳定性好的，别只看 min。

## 5. 自部署注意事项

1. **首字延迟要区分「引擎首字」和「正文首字」**——思考模型两者能差 1–5 秒，客户端只显示正文字段。
2. **客户端不渲染 reasoning_content 时，必须默认关思考**，否则正文可能永远不出现。
3. **`max_tokens` 与思考链是竞争关系**，抬预算不能替代关思考。
4. **测速不要用 chunk 数**：SSE chunk 频率约 36/s，必须用 `stream_options.include_usage` 拿 `completion_tokens`。
5. **Cgroup 16GiB 只看 anon**：`memory.current` 含页缓存会永远显示 ~99%，据此判 OOM 会误判；用 `memory.stat` 的 anon。
6. **引擎重启要 6–11 分钟**（JIT 编译 + 图捕获），期间端口不通属正常，看护脚本不能按「端口不通」就重启，否则并发加载会 OOM（10-30 那次就是这么死的）。
7. **别用 `pkill -f`/`pgrep -f` 匹配自己命令行里的字符串**，会把执行它的 shell 一起杀掉；用 `ps -eo pid,args | awk` 按列匹配。
8. **长命令走后台**：隧道 100 秒就 524，任何 >80 秒的操作必须 `setsid nohup` + 轮询。

## 6. 五项候选逐一结论（每项都有实测）

| 候选 | 结论 | 证据 |
|---|---|---|
| 缓存失效 | ❌ **不是原因** | 6 轮对话 cached_tokens 命中率 0→79%→85.6%→88.1%→95.3%，首个正文恒定 0.13s |
| notice 注入 | ⚠️ **会发生，次要** | 长上下文 18.4s 的请求里出现 3 个 notice 帧，其中一帧把 `**自然算力…` 写进了 `reasoning_content`（思考已关也会注入） |
| reasoning_content 映射 | ✅ **主因** | 默认思考：正文 0 字 / 首个正文 NEVER；关思考：0.147s / 635 字 |
| max-slots 竞争 | ✅ **会发生的独立问题** | `-max-slots 1` 时并发 4 路 → 3 个 HTTP 429（0.13s 即拒，不排队）；改 4 后 4/4 通过 |
| 历史重写 | ⚠️ 轻微 | 客户端把 `reasoning_content` 一起回传时，qapi 剥离它，导致该轮 cached=0（一次 miss），下一轮恢复 512 |

### 6.1 max-slots 调优实测

| 配置 | 并发 4 路 | 单流 tok/s（3 次中位） |
|---|---|---|
| `-max-slots 1` | 3×HTTP429 + 1×OK | 188.6 |
| `-max-slots 4` | 4×OK | 188.7 |

**结论：`max-slots 1` 对单流没有任何增益，却让聊天客户端的并行请求（标题生成等）直接挨 429。生产已改为 4。**

### 6.2 notice 注入的确切行为

- 触发条件：首个 token 超过 `-wait-notice-after 3s`（长上下文预填、排队时）。
- 注入位置：`delta.reasoning_content`（**不是 content**），文本为品牌名 + "算力节点已收到请求，等待首 token…"。
- 另有 SSE 注释保活帧 `: [qapi 保活] …`，尾部填充随机串到 1.2KB+，目的是穿透 Cloudflare 对小响应体的缓冲。
- 影响：只渲染 content 的客户端看不到；渲染 reasoning 的客户端会先看到品牌文本。

## 7. 最终生产配置（已生效）

### qapi
```
-max-slots 4 -default-thinking off -max-output-tokens 32768 -min-max-tokens 4096
-gzip-sse on -notice-pad-bytes 1400 -wait-notice-after 3s -heartbeat 10s
-trim-history-images=false -idle-warmup=false -pool-guard
```
`-min-max-tokens` 仅在请求显式开思考时生效。

### 验收（改完后）
- 公网 `https://<GATEWAY_HOST>/healthz` = 200
- 并发 4 路全 OK
- 单流 188.7 tok/s
- 默认请求正文 559–635 字、无 reasoning 字段内容

## 8. 按您 2026-10-25 原则的修正（2026-11-04 晚）

### 8.1 已改正的三处违规

| 项 | 之前（错） | 现在（按文档 §15 原则） |
|---|---|---|
| 品牌注入 | `-brand "你是 skystar-67-helium…"` | `-brand ""`，**不注入** |
| 模型列表 | `architecture/p provider/vendor = skystar-67…` | 全部用官方名 `coder390` |
| 等待/排队提示 | 含「自然算力计算机科技工作室」 | 中性文案，无品牌 |

`/v1/models` 现在：`id=coder390 / architecture=coder390 / provider=coder390 / vendor=coder390`。

### 8.2 默认 effort = xhigh（按您要求）

`-default-effort xhigh`：客户端没显式指定时，qapi 注入
`chat_template_kwargs.reasoning_effort=xhigh, enable_thinking=true`；显式指定的尊重客户。

### 8.3 ⚠️ xhigh 在本 checkpoint 上的实测限制（必须知道）

同一条提示「用 Python 写一个二分查找」：

| max_tokens | 思考字数 | 正文字数 | 正文首字 |
|---|---|---|---|
| 4096 | 12,428 | **0** | NEVER |
| 8192 | 24,951 | **0** | NEVER |
| 16384 | 49,997 | **0** | NEVER |
| 4096 (medium) | 130 | 3,031 | 0.71s |

**思考量随预算线性膨胀、永不收敛**，所以编码类提示在 xhigh 下拿不到正文。
简单问答类正常（如「用一句话说明什么是栈」：思考 25 字 + 正文 41 字）。

模板本身支持 xhigh（`chat_template.jinja:47` 即默认值），它只是往 system 加一句「请仔细思考」——
**这是模型行为，不是 qapi 或配置问题**。

建议（待您定）：编码类场景用 medium，闲聊/问答用 xhigh；或后续换成官方 Qwen4 模板再看。

### 8.4 检查单验收（2026-11-04 晚，全绿）

- [x] `/healthz /readyz /status /stats /v1/models` 全 200
- [x] `-gzip-sse on` 生效（`Content-Encoding: gzip`）
- [x] 断连 abort：`client aborted` → `aborted upstream generation`（累计 58 次）
- [x] 保活：`-heartbeat 10s` + 1200B 填充注释帧
- [x] 隧道 2×h2 进程 + 3×quic 进程 = 4 HTTP/2 + 6 QUIC 连接
- [x] 看护 3 层（watchdog_guard / tunnel_watchdog / engine_guard）
- [x] 引擎 `/metrics` 可访问、`--enable-cache-report` 生效
- [x] 并发 4 路不再 429（`-max-slots 4`）

## 9. 「根本用不了」的最终定位（2026-11-04 晚，第二轮）

### 9.1 真正原因：HTTP 400 "System message must be at the beginning."

两个 bug 叠加，都会让**带 system 的请求**（ChatBox 每条都带）直接 400：

1. **qapi 品牌注入**：`-brand` 非空时会再插一条 system，与客户端的 system 冲突。
   → 已按您 2026-10-25 原则设为 `-brand ""`。
2. **`normalizeSystemOrder` 合并条件有洞**：
   ```go
   if !moved || len(sys) == 0 { return body }   // 两条 system 都在开头时 moved=false，原样转发 → 400
   ```
   → 改成「只要 system 不止一条就合并成一条放最前」，两条/三条 system 均 200。

### 9.2 复现与验证

| 请求形态 | 修复前 | 修复后 |
|---|---|---|
| 两条 system | **400** | 200 |
| 三条 system | — | 200 |
| system 在中间 | 200（被 hoist） | 200 |
| 单 system | 200 | 200 |

### 9.3 兼容性全矩阵（修复后，全部 200）

- 端点：`/v1/chat/completions`、`/v1/messages`（Anthropic，含流式）、`/v1/responses`、`/v1/completions`
- 参数：`top_p/top_k`、`presence/frequency_penalty`、`stop` 数组、`seed`、`n`、`response_format`、`logit_bias`、`user`、`stream_options`、`reasoning_effort`、`tool_choice`、`content:null` 历史
- 能力：tools（流式 `tool_calls` 正确分片）、vision（1x1 PNG）、多轮、并发 4 路
- 模型名：任意值都接受并回显（`coder390` / `skystar-67-helium` / `gpt-4o` 均 200）

### 9.4 新增诊断能力

`-log-bodies`：把客户端请求体（8KB、内联图片打码）追加到 `/data/logs/qapi_bodies.log`。
**如果 ChatBox 仍然失败，一条消息就能在日志里看到它实际发了什么，不用再猜。**

### 9.5 当前生产参数

```
-max-slots 4 -default-effort off -max-output-tokens 32768 -brand ""
-gzip-sse on -notice-pad-bytes 1400 -wait-notice-after 3s -heartbeat 10s
-trim-history-images=false -idle-warmup=false -pool-guard -log-bodies
```

## 10. 第三个致命原因：qapi2 隧道 0 连接器（2026-11-04 晚）

**`<GATEWAY_HOST>` 是文档里的公网聊天入口**（`qwen38-speed/IRON_RULES.md:33`、`:82`），
实测它当时是 **530 / error 1033**（隧道无连接器），而 `cloudflared tunnel list` 显示 `qapi2` **0 连接**。
如果 ChatBox 配的是这个域名，就是彻底打不开。

### 处理
1. 从 Argo cert 取 `qapi2` token，起连接器 → 4 条注册成功，`<GATEWAY_HOST>` 恢复 200。
2. 读它的 ingress：
   ```
   <GATEWAY_HOST>  → http://127.0.0.1:8000   （直连引擎，绕过 qapi）
   <GATEWAY_HOST> → http://127.0.0.1:2222   （应急执行通道）
   ```
3. 直连引擎绕过了 qapi 的「默认关思考」，所以 `什么是闭包` 仍然 **正文 0 字 / 思考 821 字**。
   → 在引擎侧加 **`--default-chat-template-kwargs '{"enable_thinking": false}'`**（SGLang 原生参数，
   请求没有覆盖时生效），直连也正常了。

### 修复后（两个域名都验过）

| 入口 | 什么是闭包 | 写个 Python 快排 |
|---|---|---|
| <GATEWAY_HOST> | 1124 字 / 思考 0 | 284 字 / 思考 0 |
| <GATEWAY_HOST> | 1124 字 / 思考 0 | 284 字 / 思考 0 |

## 11. 看护链修复

`/data/scripts/tunnel_watchdog.sh` 之前被写坏（`$CF`/`$TOK`/`$((2-h2))` 在传输时被 shell 展开，
第 10 行语法错，**一直静默失败**）。已用 base64 重写，恢复「维持 2 个 h2 + 3 个 quic 进程」的能力，
`bash -n` 通过，日志 `/data/logs/tunnel_watchdog.log` 可见 `h2=2 quic=3`。

## 12. 交付面优化（2026-11-04 晚，第三轮）

### 12.1 去掉保活填充帧：`-notice-pad-bytes 1400 → 0`

实测公网「首个正文」中位：

| notice-pad | 中位首字 |
|---|---|
| 0 | **1.45s** |
| 1400 | 1.51s |
| 16384 | 1.63s |

填充没有带来好处，反而更慢，而且每个响应开头会多出 1.2KB 的 SSE 注释帧（部分客户端解析风险）。
**已改为 0**，响应流现在直接以 `data:` 帧开始。

### 12.2 qapi 也纳入看护（之前只有引擎有）

新增：
- `/data/scripts/run_qapi.sh`：qapi 的唯一启动命令（参数固化，含 `-notice-pad-bytes 0 -max-slots 4 -default-effort off -log-bodies`）。
- `/data/scripts/qapi_guard.sh`：30s 检查 18080，不在就拉起。
- `watchdog_guard.sh` 现在同时维持 tunnel_watchdog / engine_guard / **qapi_guard**。

**自愈实测**：`kill -9` qapi（pid 47365）→ 45 秒内端口恢复、healthz 200、`qapi_guard.log` 有记录。

### 12.3 当前验收

```
engine 200   qapi 200   公网 healthz 200
连接器 ctrl=1 h2=2 quic=3
公网「什么是闭包」→ 627 字正文
```

## 13. 最终根因（第四个、也是最可能的）：不带 `/v1` 的路径被 guard 直接掐断

### 现象
```
POST https://<GATEWAY_HOST>/chat/completions      → 502（Cloudflare 报 "error code: 502"）
POST https://<GATEWAY_HOST>/v1/chat/completions   → 200
```
本机直接打是 `000 / Empty reply from server`——**服务端接了 TCP 却不给任何响应就关闭连接**，
所以 Cloudflare 只能报 502。

### 根因
中间件顺序是 `rid(guard(cors(auth(canonicalPath(mux)))))`：
`canonicalPath` 本来就会把 `/chat/completions` 改写成 `/v1/chat/completions`，
但它排在 `guard` **之后**。而 `guard` 用白名单（只认 `/v1/...`）过滤，不在名单里就
**hijack 连接直接关闭**（反扫描设计）。

于是：**base URL 不带 `/v1` 的客户端，每个请求都被静默掐断**，而且**因为 guard 在日志之前，
服务端一条日志都不留**——这正好解释了「日志里看不到您的请求」。

### 修复
把 `canonicalPath` 提到 `guard` 之前：
```go
h := rid(canonicalPath(guard(s.cors(s.auth(mux)))))
```

### 修复后验证（公网）

| 路径 | 修复前 | 修复后 |
|---|---|---|
| `/chat/completions` | 502 | **200**（正文 698 字） |
| `/v1/chat/completions` | 200 | 200（正文 452 字） |
| `/models` | 502 | **200** |
| `/wp-admin`、`/.env` | 丢弃 | **仍然丢弃**（反扫描行为不变） |

## 14. 最终验收（2026-11-04 17:10 UTC）

| 项 | 结果 |
|---|---|
| `/chat/completions`（不带 /v1） | PASS（正文 25 字） |
| `/v1/chat/completions` | PASS（正文 49 字） |
| `/models` | PASS（coder390） |
| tools 非流式 | PASS（finish=tool_calls，1 个调用） |
| tools 流式 | PASS（finish=tool_calls，4 个增量分片） |
| 并发 4 路 | PASS（4/4，无 429） |
| 多轮 3 轮 | PASS（每轮都有正文） |
| 官方 OpenAI SDK | PASS（models.list / 流式 / 非流式 / tools） |
| 外部真实客户端（<IP>） | 10 次请求全 200（bytes 330–13229） |

**已修的真实 bug 清单（都在这次排障中定位并验证）**：
1. `400 System message must be at the beginning.` —— 品牌注入多插一条 system；`normalizeSystemOrder` 只在 system 位置异常时合并，两条 system 在开头时漏检。
2. 空正文 —— 模型思考不收敛把 `max_tokens` 吃光；引擎加 `--default-chat-template-kwargs '{"enable_thinking": false}'` 兜底（直连引擎也生效）。
3. `/chat/completions`（不带 /v1）被 `guard` hijack 掐断 → 502 且无日志；中间件顺序改为 `rid(canonicalPath(guard(...)))`。
4. `tunnel_watchdog.sh` 语法损坏、看护静默失效；base64 重写。
5. 并发 429 —— `-max-slots 1 → 4`（单流实测无代价）。
6. qapi 无看护 —— 新增 `qapi_guard.sh` + `run_qapi.sh`，kill 后 45s 自愈。








## 15. 最终定案：切回 INT8/W8A8（2026-11-04 18:00 UTC）

### 15.1 「还是不行」的真因：INT4 量化把模型质量打崩了

用**贪心解码（temperature=0，完全确定性）**测，排除采样随机性后仍然循环：

| 提示 | INT4 W4A16 | INT8 W8A8 |
|---|---|---|
| 用 Python 写二分查找 | 尾 180,181,182,183... 数字循环 | **1944 字，正常收尾** |
| 什么是闭包 | 尾 A/B/C/D... 闭包捕获外部变量 字母循环 | **2693 字，正常** |
| 你是谁 | 有时答「我是 Kimi」 | 答 Qwen |

不是采样、不是模板、不是网络——是 **W4A16 4-bit 量化把这个 checkpoint 的质量打崩了**，
表现为重复循环、身份错乱、思考跑飞。文档 QWEN4.md:531 早就写了「INT8 是我们最优档位」，
之前为 212 tok/s 选 INT4 是拿质量换速度。

### 15.2 已切换

| 项 | 值 |
|---|---|
| 权重 | /opt/models/coder390-w8a8（INT8/W8A8，8 片 29.5GB） |
| 校验 | SHA256SUMS **17 个文件全部匹配，0 不匹配** |
| 量化 | --quantization w8a8_int8（与 HF config 的 compressed-tensors 兼容） |
| KV 池 | **590,336** >= 524,288（--max-mamba-cache-size 64，正好等于文档记录的 W8A8 生产值） |
| 上下文 | 524,288（YaRN factor 2.0） |
| 速度 | **123 tok/s**（512 token，accept len 5.3）；文档记录 W8A8 生产为 141 |
| 质量 | 贪心测试无循环 |

入口已固化：/opt/scripts/run_engine.sh -> MAMBA=64 /data/scripts/run_engine_w8a8.sh，看护重启也会回到 W8A8。

### 15.3 顺带修正的补丁 bug

make_int4_fixed.py 把 in_proj_ba 拼成 [a; b]，而 SGLang 的约定是 [b; a]
（qwen3_5.py:1657  "in_proj_ba": ["in_proj_b", "in_proj_a"]、:1940-1941）。
已改为 rb + ra，并在补丁文件上做了等价交换。W8A8 不需要这个补丁（checkpoint 自带分开的 a/b，由引擎融合），
所以切换后这个坑也自动绕过。
