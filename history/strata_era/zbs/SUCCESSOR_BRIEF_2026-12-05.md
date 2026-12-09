# 给接手人的完整任务书（2026-12-05）

> 这份是“给人直接看”的版本。先读 `/home/<USER>/zbs/本会话主文档.md` 的 **F.18.143**，再读这份。  
> 不要以 `AGENTS.md` 的旧 handoff 为准：它还是 Qwen3.8 IQ3S / 512K batch8 的旧状态，已被当前 Qwen4 取代。
>
> 当前 goal：`goal-21a629e6-8fde-4c9c-a0f2-73664ff5a3b6`，已暂停；硬目标 6500/200/4·16/共享KV/Loop必须开。

---

## 0. 当前事实（以 2026-12-05 交接时为准）

- 主机：A100 80G Pod `<POD_HOSTNAME>`
- 模型：Qwen4-35B-A3B UD-Q4_K_XL
- 引擎：Strata `/opt/strata/strata`，`http://127.0.0.1:8080`
- 上下文：1M
- 单槽，**Loop 2 遍 + MTP spec3**，`int8 KV`
- qapi：`127.0.0.1:18080`，公网 `https://<GATEWAY_HOST>`
- qapi **max-slots 1**（今天改的，旧为 8；这是已知倒退，但 qapi8 本身救不了单槽）
- 视觉：CPU `strata-vision`，`images:true`
- GPU 约 44.2G used / 37.1G free；host 约 13.5G；`oom_kill 0`
- 生产“能跑”，**不达标**：
  - 150K high prefill 约 **3,798–3,820 tok/s**
  - 150K high decode 约 **113 tok/s**
  - Loop off prefill 约 **4,481**
  - 历史同口径 90K 无 Loop 约 **6,988**（当前未复测）
- 当前配置里写入了 sm80 prompt bundle，**未做 A/B/质量门**，是最大不确定项。
- qapi 当前二进制 `/opt/qapi_zh.new`：加了 body read 日志，读失败返回 400，不再 503；`max-output 8192`、`min-max 1024`、notice 全关、`pad1400`。
- **旧 Qwen3.8 IQ3S batch8-cc / kvgrow 配置和旧 build 已不在当前 pod。**
- **旧共享 KV 没有真正完成**：PR #1614 未移植；llama.cpp `--kv-unified` 真共享但太慢（单流 77.6，16 并发聚合 33.5）。

---

## 1. 用户从头到尾的硬要求

### 1.1 最早的 31 条（F.18 §18.1；部分已被 Qwen4 取代，必须逐条看）

1. A100-80G 跑 SC117/Qwen3.8-Flash-Next IQ3_S + Strata，mmap 专家 + MTP。  
   → **已换代**：现在是 Qwen4-35B-A3B UD-Q4_K_XL；其余“A100 + Strata + MTP”仍有效。
2. 启动参数/服务调到最佳，最大化 token 速度、prefill、TTFT。
3. 预热不能影响生成 tok/s。
4. 充分发挥 A100，qapi 最优。
5. 尽力 1M；开不了给实测原因和最佳替代。  
   → 当前 1M 已开。
6. 完成验收/回滚；不做持续监控。
7. 不通走镜像；性能优先；版本影响性能优先最新。
8. 配置必须和历代一致或更好，不允许漏配/降级。
9. qapi 不做品牌包装，模型名与权重一致。
10. 不自编译为默认；官方无 sm80 才允许本地 sm80。
11. DFlash/DFlash2/DSpark 全网找；能上就上，不能上说明。
12. MTP draft 要调优。
13. 前缀缓存/缓存命中要生效，降低 TTFT。
14. 默认思考要高；无 max 映射最高档。
15. qapi `reasoning_content` 字段正确。
16. 等待/排队 notice 等自定义注入删掉。
17. gzip：先 auto，后 on；最终 **gzip-sse on**（当前 Qwen4 是 off，属于未恢复项）。
18. 客户端模型列表/DSH 配置完整。
19. **CF Tunnel 必须 5 条 h2 + 7 条 quic = 12 条连接。**
20. 开发机→CF 只 IPv4；客户端→CF 全球接入，不控制客户端边缘。
21. **CF 边缘节点各自测速，挑延迟最低/最快绑定；不能只绑一个 IP，按连接分散。**
22. 控制命令隧道放 `/data`，自动重启；OOM 后自己恢复。
23. 除控制隧道，模型/llama/qapi/Strata/构建目录放 `/opt`。
24. 重要小文件 `/data` 备份；模型不整份备份，用 manifest/checksum/HF 重下。
25. 不允许 OOM；操作前看资源/峰值/风险，动态调整。
26. 不在生产 Pod 全核编译；开发机就是 A100 Pod；构建限内存/低并行，先停服务。
27. 不为省 token/省钱降思考质量；每句话/操作思考拉满。
28. 重要文件/配置/事故/恢复只写一个主文档，不新建一堆。
29. 不随意重启 DSH web。
30. 生产项目，用户时间/金钱/数据重要，不拿生产做实验。
31. 最终交接列全要求/配置/事故/恢复，不漏。

### 1.2 最新硬目标（必须满足，不允许降级）

- **prefill ≥ 6,500 tok/s**
- **decode ≥ 200 tok/s**
- **4 并发、16 并发时 token 速度不下降**
- **共享 KV**
- **Loop 必须开**，不能关 Loop、不能降质量、不能降上下文、不能降功能
- 显存尽量用满 80G
- 允许任何架构、fork、源码魔改、内核、调度器、vLLM/llama/Strata 替换、多进程/多卡
- 不得以“引擎不支持/要专用 Pod”为停止理由
- 多模态/PLE/思考/量化档位动之前必须报告并获准

### 1.3 变更与运行纪律

- 生产改动必须用户明确点头；一次只改一个变量。
- 先写回滚，再建新通路再拆旧。
- 不在生产全核编译；OOM 红线，只看 `memory.stat` 的 `anon`。
- 安装/构建/大文件只在 `/opt`；`/data` 只日志/备份。
- 不杀 sshd/cloudflared/控制隧道；`pkill` 用 `[x]`。
- 不用 `<GATEWAY_HOST>`；不擅自改 DNS/Argo；不重启 DSH web。
- 验收：外部客户端真实路径 + 质量门；HTTP 200 不等于可用。
- 性能结论要 tok/s、step、accept、GPU util/带宽四件套；未验证写“未验证”。
- 沟通称“您”；动手前五行声明；结论只写主文档。

---

## 2. 任务顺序（修正后的起点）

**错误起点**：先恢复 qapi max-slots 8。  
qapi8 只是把请求排进单槽引擎，不解决首字/并发。qapi 是最后一步。

正确顺序：

0. **先修引擎架构**：共享 KV 池 + batch 路径接 Loop。
1. **共享 KV 池**：把 PR #1614 `--kv-pool-tokens` 思路移植到当前 Qwen4 引擎（基于 0.1.50，当前 0.1.74 没有）。
2. **batch 接 Loop**：
   - `loop_adapter.hpp` 接口加 `slot`；
   - `LoopAdapterStore` 的 `d_lora_tmp/d_ws_ns/d_ws_na/d_ws_rms` 按 slot 拆；
   - `verify.cpp` 用 `rows[t]` 传 slot；
   - GDN/QSA 每槽状态对齐；
   - 共享 KV 按 `loop_key` 分桶。
3. 有了共享 KV + batch，再恢复 qapi8。
4. **正文 TTFT 仪器**：`upload_read_ms / queue_ms / vision_ms / engine_prefill_ms / first_content_ms / decode_tok_s`，以及 4/16 路 per-stream TTFT。不要用 qapi `ttft_ms`。
5. **profile，不猜**：`STRATA_TRACE=1` + nsys/ncu；固定 90K/150K、high/off；定位 GDN/QSA/Loop/MoE/file tier。
6. **当前 Pod 就是开发机（用户已确认）**：不再找新开发机。编译/测试在 `/opt`；测试前必须停 8080 或起隔离端口（如 8081），并取得用户明确维护窗口；不能边跑生产边全核编译，不能 OOM。
7. **分支 `loop-batch`**，门槛：单路 greedy 一致；2/4/16 槽不 non-finite；4/16 槽不 OOM；首字/吞吐有数据；否则回滚。
8. 若 profile 证明单卡 80G + Loop2 物理到头：prefill/decode 分离、多卡、vLLM/SGLang + Loop 适配、重写 Loop recurrent pass；不拿参数表当方案。

---

## 3. 对我上一版交接的修正

1. **起点不是 qapi8**。正解是共享 KV + batch Loop；qapi 最后。
2. **旧 Qwen3.8 的 125B 不是问题**：它是 A6B，每 token 只算 6B；Qwen4 3B×Loop2 也约 6B。  
   旧模型快是因为 **batch8 + 无 Loop + 90K + IQ3S + 旧 sm80 build**，不是总参数大。
3. **旧 batch8-cc/kvgrow 只是“容量共享/评估”**，不是真正统一 KV；PR #1614 没合。
4. **150K high prefill 38–40s**；3–4 分钟里包含长输出和单槽排队，不是纯 prefill。
5. **9.5MB 上传实测 9.7s**，不是 3–4 分钟主因；但仍应压图/减 history。
6. **qapi 的 `ttft_ms` 是早期 SSE，不是正文首 token**。
7. **当前 qapi max-slots 1 和 sm80 bundle 都是未验证/倒退项**；不要拿来当成果。

---

## 4. 需要用户/接手人补的东西

1. **当前 Pod 就是开发机**
   - 主机：`<POD_HOSTNAME>`，A100 80G。
   - 用户已确认：**不需要新开发机**，就在当前 Pod 上做。
   - 入口：用户提供的命名隧道/SSH key；`F.18.137` 的 `pals1` 已关闭，quick tunnel `<QUICK_TUNNEL_HOST>` 已 DNS 失效，忽略。
   - 风险：当前 Pod 同时是生产；测试前必须停 8080 或起隔离端口，先写回滚；不能在跑生产时全核编译。
2. **优先级**
   - 建议：先只读基线/profile → 停服维护窗口 → batch Loop+共享 KV 代码 → qapi8 → TTFT/质量验收。
   - qapi 不是起点。
3. **生产冻结**
   - 当前 8080/qapi18080/CF 保持现状，直到用户给维护窗口。
   - 只读核对（ps/health/metrics/anon）可以；改 `AGENTS.md` 指针要先获准。
4. **模型**
   - 当前 Pod 部署同款：Qwen4-35B-A3B UD-Q4_K_XL + Strata + `mmproj-BF16` + `mtp-rt` + `Qwen4-35B-A3B-Loop.safetensors`。
   - 不换 IQ3/Q2 降质量，除非用户明确批准。

---

## 5. 当前可交付物/路径

```text
主文档（唯一真相）：/home/<USER>/zbs/本会话主文档.md（F.18 最新）
上一版交接：/home/<USER>/zbs/HANDOFF_2026-12-05.md（§8 起点已修正）
当前引擎配置：/opt/strata_qwen4_mtp.json
配置备份：
  /opt/strata_qwen4_mtp.prevision.json
  /opt/strata_qwen4_mtp.prefill8192.json
  /opt/strata_qwen4_mtp.kvint8.json
  /opt/strata_qwen4_mtp.gdntc.json
引擎源码：/opt/strata-src
引擎构建/实验：/opt/strata-build-engine
qapi 源码：/opt/qapi_build_new2（新）/opt/qapi_src（旧完整）
qapi 二进制：/opt/qapi_zh.new（当前）、/opt/qapi_zh（旧备份）
vision：/opt/vision-build/bin/strata-vision
模型：/opt/models/qwen4-q4/
Loop：/opt/models/qwen4-strata/Qwen4-35B-A3B-Loop.safetensors
```

当前 qapi 启动命令（参考，不要直接重启生产）：

```bash
/opt/qapi_zh.new \
  -listen 127.0.0.1:18080 \
  -upstream http://127.0.0.1:8080 \
  -model qwen4-35b-a3b-ud-q4_k_xl \
  -context-length 1048576 \
  -overflow-context-length 1048576 \
  -max-slots 1 \
  -gzip-sse off \
  -notice-pad-bytes 1400 \
  -wait-notice-after 0 \
  -queue-notice-after 0 \
  -heartbeat 10s \
  -default-effort high \
  -max-output-tokens 8192 \
  -min-max-tokens 1024 \
  -pool-guard
```

当前引擎启动命令：

```bash
cd /opt/strata-src/terminal
LD_LIBRARY_PATH=/opt/strata PYTHONPATH=. \
  /opt/conda/bin/python serve/server.py \
  --engine strata --config /opt/strata_qwen4_mtp.json \
  --host 127.0.0.1 --port 8080 --parallel 1
```

---

## 6. 交接底线

- 不要先改 qapi 槽数当优化。
- 不要拿 3–4 分钟体感当 prefill 数字；先分四段测。
- 不要再承诺“抄旧 Qwen3.8 参数”。
- 不要把 Loop off 当达标。
- 不要在生产 8080 上做 batch/Loop 编译测试。
- 没有共享 KV + batch Loop 的代码，就不要说“共享 KV 已解决”。

---

## 7. 给接手人的第一句话

> 先只读核对 `/opt/strata_qwen4_mtp.json`、qapi 进程、`/health`、`/data/logs/engine_child.log` 最近 20 条 `prompt ... read in`，确认当前状态；当前 Pod 就是开发机，向用户要维护窗口后再停服测试。不要先改 qapi，不要先调 prefill/kv/loop 参数。

---

## SSH 入口与密钥（用户要求写入）

```text
host: <GATEWAY_HOST>
port: 22
user: root
```

登录（必须走 `<POD>` 别名；直连 22 端口不通）：

```bash
ssh -i /home/<USER>/zbs/handoff_ssh/id_ed25519 <POD>
```

`<POD>` 是本机 `~/.ssh/config` 的 Host 别名：`HostName <GATEWAY_HOST>`、`User root`、
`ProxyCommand /home/<USER>/bin/cloudflared access ssh --hostname %h`。

密钥文件（本机交接目录）：

```text
/home/<USER>/zbs/handoff_ssh/id_ed25519       (0600, 私钥副本)
/home/<USER>/zbs/handoff_ssh/id_ed25519.pub   (0644, 公钥)
```

原始密钥：

```text
/home/<USER>/.ssh/id_ed25519
```

私钥只通过本机文件交接，不要公开粘贴到聊天/工单。
