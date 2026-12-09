# RULES.md(523行) + OPS.md(3828行/68章) 逐字读完要点（2026-10-29 本机）

## 称呼/交互
- 一律称「您」，任何文档回复都不得用「你」。提问先回答，再调用工具。
- 不擅自降级：单流 ≥1000 tok/s 是硬指标，"600 能跑" 属降级，不许提。
- 只用可验证事实；未验证写"未验证"。不用"应该/大概"。

## 未经您明确指令，不得对服务器做任何操作（最高优先级）
- 允许无需授权：读文档、写文档、思考、回答。
- 禁止：mkdir/下载/拉清单/装包/编译/起服务/杀进程/改配置/清缓存/试跑。
- 风险判断权在您。

## 动手前五行声明（缺一行不许执行）
已读：RULES.md 全文 + OPS.md §xx / 依据：哪几条 / 预检：架构名·张量前缀·形状常量·内存峰值 / 动作 / 失败影响

## 硬技术事实（OPS 全篇结论）
- 目标机 A100-SXM4-80GB / 4 vCPU(cgroup) / 16GiB(cgroup,无swap) / /data JuiceFS 30G 持久 / /opt 易失。
- 资源结论只看 cgroup：memory.max / cpu.max / memory.stat 的 anon；free、nproc 是宿主机，不可用。
- 内存指标只用 RssAnon，禁止用 VmRSS（mmap 文件页会误杀）。
- pkill 模式必须 [x] 写法；杀常驻服务先按端口找 owner 再 kill，杀完验证端口空闲。
- 持久化铁律：永久资产 → /data；/opt 只放可重建物；下载必须 .part + size/sha256 校验 + mv，禁止 curl -C -。
- 单一写入者；产物双份（/opt 运行 + /data 持久）。
- 长任务后台化 setsid nohup，巡检 ≤60 秒，同时查通道/进程/产出。
- DNS 用阿里 DoT <IP>:853（SNI dns.alidns.com），kit/dotdns.py 现成，勿重写。
- 下载 <5MB/s 立刻换源；GitHub 直连禁止用于大文件；优先本地 venv 复用。
- 已被否决、不许再提：llama.cpp/ik_llama.cpp GGUF(80-100 tok/s)、vLLM+FP8、自量化 INT8(llmcompressor)、16GiB 内量化 35B+。

## 性能结论（coder390 生产基线）
- INT8 W8A8 512K + DFLASH block8/8 + 草稿KV fp8 + 预填图禁用 → C1 复制型 251.8 / 代码 174.2 / 短问答 105.8 / 长文 56.2；并发16聚合 987.7。
- 铁律：草稿 config 的 block_size 必须 == 启动参数，不一致 SGLang 静默降级(接受腰斩)。改参数去就模型，不改模型。
- 预填 CUDA Graph 实测每次 TTFT +0.7s → 永久禁用。
- radix 缓存灌满会掉 10%+，先 POST /flush_cache 再怀疑配置。
- HTTP 200 ≠ 可用；判健康看 body / stats 的 engine 无 error / ttft_samples 增长。

## Whittle-45B (qwen4_exp) 现状与硬墙
- 主机派发墙：exllamav3 CUDA Graph 按层抓，每 token 40 次 Python 循环 → 单流 1000 需主机 ≤1ms/前向 或 A≥8 投机。
- 16GiB 容器量化 45B 已三次撞墙：anon 峰值 ≥15.8GB。结论：要么换 ≥64GB 内存机器量化，要么用现成量化产物。
- 可跑通的窄条件：标定 -cr 64 -cc 2048 + -hreg 0.01（否则 Hessian 奇异）+ anon 守卫 12GB(12582912KB)。
- PLE：A100 上 file 后端不可用（cudaDevAttrPageableMemoryAccessUsesHostPageTables=false），只能 pinned；BF16 表 20GB 装不进 16GiB → 用无需量化的 BF16 表 + 显存流式。
- 量化一旦开跑，任何情况不许 kill；kill 在检查点附近 → job state 失效 → 从头再来。
- MTP 嫁接：Whittle 自身 checkpoint 无 MTP 张量；基座是 **Qwen3.8 代 qwen4_exp**（不是 Qwen3.6-35B-A3B）→ 必须从同代官方仓库取，且先核对 base_model + config 一致。

## 通道
- 命名隧道 <GATEWAY_HOST> → pod 内 cloudflared run --token → localhost:2222 → nxec.py（执行通道）。
- 本机 nx.sh 就是客户端：curl -X POST https://<GATEWAY_HOST>/x/$T --data-binary "<cmd>"，token 在 /tmp/nx_token。
- 双层看护：watchdog_guard.sh(10s) → tunnel_watchdog.sh(5s) + nxec_watchdog.sh(10s)。
- 恢复一行：pod 内 bash /data/scripts/boot.sh（DNS+x.py+cloudflared+看护）。
- Cloudflare 凭据在本机 ~/.cloudflared/cert.pem（zone example.com / account 8c6ce701…/ apiToken cfut_…），可直接调 API 建隧道与 DNS，不必向您索要。
