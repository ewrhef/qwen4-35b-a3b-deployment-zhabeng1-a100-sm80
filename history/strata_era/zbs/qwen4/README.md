# Qwen4-27B Day-0 kit（2026-11-05 接手版）

这套是做给"发布即部署"用的：检测 → 探仓库 → 下载 → 生成配置 → 起引擎 → 验收 → 切 qapi。
当前生产是 **coder390 W8A8 INT8 + DFlash2 b12**（不是 INT4），qapi 18080，公网 <GATEWAY_HOST> 200。

## 0. 当前状态（2026-11-04 19:30 UTC 实测）

| 项 | 值 |
|---|---|
| GPU / 显存 | A100-SXM4-80GB / **80.0 GiB 已用（97.7%）**：引擎 79.5 + 草稿 0.5；启动时空闲 5.4G，运行后约 1.9G |
| 引擎 | SGLang 0.5.22，torch 2.14.1+cu130，:8000，KV 池 **590,336**，ctx 524288 |
| 模型 | /opt/models/coder390-w8a8（INT8/W8A8，30.4GB）|
| qapi | /data/qapi/qapi_zh（6,398,212 B）:18080，max-slots 4，默认关思考 |
| 隧道 | qapi 2×h2 + 3×quic + 控制隧道 1 条（a100gudingsuidao）|
| 看护 | watchdog_guard → tunnel_watchdog(15s) / engine_guard(30s) / qapi_guard(30s) |
| 磁盘 | / 728G 可用；/data 30G 仅 20M（放脚本/日志/qapi）|
| Qwen4 | **尚未发布**（GitHub/ModelScope/HF 全部无权重）；社区仅 IteraCompute 空仓库 |

## 1. 监测（发布当天自动报警）

```bash
bash /data/qwen4/qwen4_check.sh          # 单次；HIT=已发布，COMMUNITY=社区量化，NO_HIT=没有
INTERVAL=600 setsid nohup bash /data/qwen4/qwen4_watch.sh >/dev/null 2>&1 &   # 10 分钟一轮
tail -f /data/logs/qwen4_watch.log
```

四路信号：GitHub QwenLM 组织新仓库、ModelScope 候选 ID、hf-mirror author=Qwen 最新列表、
检测还包含 GitHub/HF 的**直连探测**（Qwen4、Qwen4-27B、Qwen4-Max 等），不受 GitHub API 限流影响；API 被限流时仍能命中。
hf-mirror Qwen4-27B 量化仓库。控制机上还有一份同样的循环（/home/<USER>/zbs/qwen4）。

## 2. 发布后 40 分钟流程

### 2.1 确认仓库（1 分钟）

```bash
bash /data/qwen4/qwen4_check.sh
python3 /data/qwen4/qwen4_probe.py <repo> --json /tmp/q4.json
```

probe 会打印：架构、层数、KV 头、上下文、量化方式、MTP/视觉/PLE、总大小、KV 池估算。
**没有 safetensors = 别下**（只是占位 README）。

### 2.2 选档位（规则固定，不临场改）

| 官方/社区给了什么 | 用什么 | 说明 |
|---|---|---|
| INT8/W8A8（compressed-tensors） | `--quantization w8a8_int8` | A100 最优，优先 |
| FP8 | `--quantization fp8` | Day-0 保底；A100 无原生 FP8 核，单流约慢 20-30% |
| BF16 | **禁止部署** | 55GB 榨干 KV 池，而且违反既定规则 |
| AWQ/NVFP4 | 备选 | 解码快、预填 -42%，长上下文 agent 不划算 |

**不自量化**（既定策略）。等官方 FP8 或社区 INT8/W8A8。

### 2.3 下载（28GB 约 10-15 分钟）

```bash
python3 /data/qwen4/qwen4_fetch.py <repo> /opt/models/qwen4-27b --workers 24
# 可选：先 --dry-run 看清单；大文件走 /data/tools/pdl.py 24 线程
```

下载器按 HF tree API 的 LFS sha256 校验，写 MANIFEST.tsv 与 .download_complete。
目前实测：hf-mirror 在 pod 上约 40 MB/s（pdl 24 并发）。

hf-mirror 不可用时用 `--source ms` 走 ModelScope：probe/fetch 均支持；其 `Sha256` 字段与文件实测一致，fetch 会自动校验。

### 2.4 生成配置（1 分钟）

```bash
python3 /data/qwen4/qwen4_prepare.py /opt/models/qwen4-27b \
  --name qwen4-27b --ctx 524288 --mem-frac 0.90
# 需要 0.5.23 时：加 --venv /opt/venv-sglang-0.5.23
# 生成 /opt/scripts/run_engine_qwen4.sh + /opt/scripts/qwen4.env
# 原生上下文 < 512K 时自动加 YaRN（factor=512K/native），备份 config.json.pre-qwen4
```

生成命令默认参数与当前生产一致：flashinfer、fp8_e4m3 KV、chunked-prefill 8192、
cuda-graph-max-bs-decode 4、禁 prefill 图、mamba 64、16 并发。
有 mtp.safetensors 自动加 NEXTN（4 draft tokens）；有视觉塔自动 --enable-multimodal。

2026-11-05 用 Qwen3.8-27B-FP8 的真实 config.json + 假 MTP 文件做过 dry-run：量化识别为 fp8、YaRN 2.0、NEXTN、视觉、模板、默认关思考全部生成正确，dry-run 不写 config。

### 2.5 起引擎（JIT 6-10 分钟，别当死锁）
#### 预期 Qwen4-27B 预演（2026-11-05，合成 config）

用 27.24B / 64 层 / FFN 14336 / 24Q-4KV / 48 GDN+16 QSA / FP8 / MTP 的合成 config 跑 prepare：
- 512K + mem 0.90 + mamba 64：KV 估算 **724,172** token（够 512K，约 1.38 倍余量）
- 1M + mem 0.95：mamba 64 只有 **855,244**（不够 1M）；mamba 32 为 **1,182,924**（够，并发约 6）；mamba 16 为 **1,346,764**（并发约 3）
- 结论：**先上 512K**；要 1M 就把 mamba 降到 32/16，并用真实权重实测。


```bash
bash /data/qwen4/qwen4_launch.sh --replace    # 会先停 coder390，再起 Qwen4
tail -f /opt/logs/sglang_qwen4.log
```

判据：端口 8000 打开；/health 200；日志出现 `max_total_num_tokens`。
**KV 池必须 ≥ 524288**，否则降 mamba slots 或 mem-frac 重来。

### 2.6 验收（3-5 分钟）

```bash
python3 /data/qwen4/qwen4_accept.py --base http://127.0.0.1:8000 --model qwen4-27b
# 深度项（30K 冷预填，约 30-60s）：
python3 /data/qwen4/qwen4_accept.py --base http://127.0.0.1:8000 --model qwen4-27b --deep
```

PASS 项：health / models / 非流式正文非空 / SSE 有正文且 [DONE] / 并发 4 路全 200。
正文为空 → 先关思考（`chat_template_kwargs.enable_thinking=false`），再看 max_tokens。

客户端兼容矩阵（21 项：OpenAI chat/completions、Anthropic、Responses、tools、JSON、
effort 别名、双 system、无 /v1 路径、4 路并发；加 --vision 测 1x1 PNG）：

~~~bash
python3 /data/qwen4/qwen4_compat.py --base http://127.0.0.1:18080 --model qwen4-27b
python3 /data/qwen4/qwen4_compat.py --base https://<GATEWAY_HOST> --model qwen4-27b --vision
~~~

2026-11-05 在现网 coder390 上实测 **21/21 PASS**。

质量冒烟（贪心解码，抓 INT4 那种数字/字母循环、空正文、身份错乱）：

~~~bash
python3 /data/qwen4/qwen4_quality.py --base http://127.0.0.1:18080 --model qwen4-27b
~~~

判据：3 项全 PASS（二分查找有代码、闭包有解释、身份答 Qwen/千问且不是 Kimi）。
2026-11-05 在现网 coder390 上实测 **3/3 PASS**（293 / 1666 / 28 字，无循环）。

速度基准（tokenizer 精确，20K 输入；--conc 4 看聚合）：

~~~bash
python3 /data/qwen4/qwen4_bench.py --base http://127.0.0.1:18080 \
  --model qwen4-27b --tokenizer /opt/models/qwen4-27b \
  --tokens 20000 --max-tokens 128 --conc 1
~~~

输出 TTFT / decode tok/s / 聚合 tok/s；与 QWEN4_SWITCH 的判据比（有 draft 130、无 draft 50）。

### 2.7 切 qapi（1 分钟）

```bash
bash /data/qwen4/qwen4_qapi_switch.sh --name qwen4-27b --ctx 524288
# 自动备份 run_qapi.sh；只改 -model / -context-length，其余参数不动
python3 /data/qwen4/qwen4_accept.py --base https://<GATEWAY_HOST> --model qwen4-27b
```

兼容提示：若有客户端把 model 名硬编码为 `coder390`，可以把 prepare/switch 的 `--name` 仍设为
`coder390`（权重是 Qwen4，名字只是标签）；SGLang 通常不校验请求里的 model 字段，但 `/v1/models` 会变。

### 2.8 回滚（任何时候）

一键回滚（停 Qwen4 → 起 coder390 W8A8 → 恢复最近一次 qapi 脚本 → 验健康）：

```bash
bash /data/qwen4/qwen4_rollback.sh            # 真回滚
bash /data/qwen4/qwen4_rollback.sh --dry-run  # 只看会做什么
```

手动回滚：


```bash
bash /opt/scripts/run_engine.sh                     # coder390 W8A8 回来
cp /data/scripts/run_qapi.sh.bak.<时间> /data/scripts/run_qapi.sh
bash /data/scripts/run_qapi.sh                     # 或等 qapi_guard 30s 自愈
```

引擎重启要 6-10 分钟；期间公网 502/断流属正常，别连续重启（16GiB cgroup 会 OOM）。

### 2.9 引擎版本双轨（已备好）

| venv | 内容 | 用途 |
|---|---|---|
| `/opt/venv-sglang` | SGLang **0.5.22** + torch 2.14.1 + flashinfer 0.7.1（生产已验证） | 默认；coder390 在跑 |
| `/opt/venv-sglang-0.5.23` | 在 0.5.22 环境上 **no-deps** 装 0.5.23（模型代码更新，kernel 沿用 0.7.1/0.4.9） | Day-0 备选 |

**注意**：IRON_RULES 记录 0.5.23 在 coder390 上 20K 冷预填 6.37s，而 0.5.22 是 4.91s（+30%），当时已回滚。
所以 0.5.23 **只作 Qwen4 新架构的备选**，不建议给 coder390 升级。
官方 cookbook 若要求 0.5.23，`qwen4_prepare.py` 加 `--venv /opt/venv-sglang-0.5.23` 即可（已支持）。
若 0.5.23 运行时报 kernel 缺函数：在副本里全量 `pip install sglang==0.5.23`（会升级 flashinfer 到 0.7.2），
再按 `/data/scripts/10_install.sh` 第 3 步重打 flashinfer CUDA13 头补丁。

0.5.22 与 0.5.23 的 `--help` 已逐项对比：本套件用到的 **31 个启动参数两版全部存在**（quantization、mamba-*、speculative-*、cuda-graph-*、default-chat-template-kwargs 等）。

### 2.10 PLE / n-gram 表（如果 Qwen4-27B 继承）

SGLang 0.5.22/0.5.23 都有 --ple-offload-embedding、--ple-offload-backend {pinned,file}、--ple-offload-dir。
A100 注意：默认 pinned 与模型权重同池，并不释放显存；file 后端面向 unified-memory（GB10/DGX Spark），A100 上不可用。
若 config 有 ple_layer_ids/ngram_embedding：先量 PLE 表大小（Flash-Next 是 47.7 GiB fp8），再决定能不能在 80GB 内同时放权重+表+KV。
qwen4_prepare.py 已会自动检测并在摘要里打印 WARN + 写 PLE=1，但不会擅自加 offload 参数。

## 3. 已知风险（发布当天会撞到的）

1. **QSA 新算子**：SGLang 0.5.22/0.5.23 都带 qwen4_exp.py，但 Qwen4-27B 若用新 arch 字符串，
   先按 config 判断；不行依次升级 0.5.23 → vLLM 0.33+ → Transformers 参考实现。
2. **MTP 路径**：官方 FP8 仓库若带 mtp.safetensors，NEXTN 直接用同目录；报错就删投机参数先跑通。
3. **模板档位**：Qwen 系模板可能只认 reasoning_effort/低档；`enable_thinking` 不认就删
   `--default-chat-template-kwargs`，改在 qapi 侧 `-default-effort off`。
4. **FP8 在 A100**：没有原生 FP8 核，速度会明显低于 INT8；质量优先可接受，追求速度等社区 INT8。
5. **512K**：原生 262K，YaRN 2.0 已在我们模型上验证；512K 冷预填约 200-500s，属正常。
6. **16GiB anon**：引擎首次 JIT 峰值 + 页缓存高；只看 /sys/fs/cgroup/memory.stat 的 anon，
   >80% 才处理，别用 memory.current 判断。

## 4. 文件清单

| 文件 | 作用 |
|---|---|
| qwen4_check.sh | 四路发布检测，HIT/COMMUNITY/NO_HIT |
| qwen4_watch.sh | 10 分钟循环，命中即退出（可被 job/定时器捕获）|
| qwen4_probe.py | 仓库探针：架构/量化/MTP/视觉/大小/KV 预算 |
| qwen4_fetch.py | 全仓下载（pdl 多线程 + LFS sha256 + MANIFEST）|
| qwen4_prepare.py | 生成 run_engine_qwen4.sh / qwen4.env（YaRN、量化、MTP、视觉）|
| qwen4_launch.sh | 停旧引擎、起新引擎、等端口、读 KV 池 |
| qwen4_accept.py | 端点/正文/流式/并发/30K 预填验收 |
| qwen4_compat.py | 21 项客户端兼容矩阵（含 tools/Anthropic/Responses/vision）|
| qwen4_quality.py | 贪心解码质量冒烟（循环/空正文/身份）|
| qwen4_bench.py | tokenizer 精确的 20K 单流 / 并发基准 |
| qwen4_qapi_switch.sh | 切 qapi 模型名与上下文，带备份回滚 |
| qwen4_rollback.sh | 一键回滚到 coder390 W8A8 + 最近 qapi 脚本 |
| boot.sh | 容器重建后一键恢复（DNS/2222/控制隧道/隧道/引擎/qapi/看护）|