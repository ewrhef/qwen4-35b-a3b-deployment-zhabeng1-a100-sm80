# 拿卡即跑 — 新机器第一天

> 这份的目标：新机器只有 CUDA 驱动、其他什么都没有，也能在 1 小时内回到 212 tok/s / 512K。
> 所有参数由 `deploy.env` 单一来源生成，并已用 `check_equiv.py` 对照生产备份脚本验证过「完全一致」。

---

## 0.1 这台新机器的具体事实（2026-11-04 实测）

| 项 | 值 | 影响 |
|---|---|---|
| GPU | A100-SXM4-80GB | 正是目标卡 |
| 初始状态 | 全空（无 venv/权重/qapi） | 走 C → B → A |
| `memory.max` | **16 GiB** | 和 10-30 死机时同一限制：**别连续重启引擎** |
| `/data` | JuiceFS，**30 G**，网络盘 | 权重不放这里；脚本/日志可放 |
| `/` | overlay，749 G 空闲 | 权重、venv、缓存都落 `/opt` |
| Python | 需 **≥3.11**（sglang 0.5.22 的硬要求） | 见 `10_install.sh` 里的前置检查 |

因此本 kit 的默认路径是 `SCRIPTS_DIR=/opt/scripts`、`LOG_DIR=/opt/logs`、`CACHE_DIR=/opt/cache`，
**故意偏离生产的 `/data`**，原因是磁盘。唯一保留生产路径的是 `QAPI_BIN=/data/qapi/qapi_zh`（7 MB，放哪都行，保留是为了跟生产逐字节对齐）。

---

## 0.5 先把 kit 放到机器上

下面 A/B/C 的命令里，**A 可以直接粘贴执行**（不依赖任何文件）；B 需要 `make_int4_fixed.py`，C 需要 `10_install.sh`。
三个办法，按省事排序：

1. **Tailscale**（推荐）：新机器加入同一个 tailnet 后
   ```bash
   curl -fsSL http://<IP>:8080/kit.tgz -o kit.tgz && tar xzf kit.tgz
   ```
   （控制机上由我开一个只读小服务，需要时跟我说一声）
2. **从旧盘拷**：如果旧 pod 的 `/data` 还在，`/data/coder390_deploy/deploy/kit` 有旧套件，但**那份是 INT8 旧档**，只能拿 `main_zh.go`，别用它的 deploy.env。
3. **直接粘贴**：把 `make_int4_fixed.py` 的全文粘过去存成文件（约 7 KB，能贴）。

---

## 0 先判断走哪条路

```bash
bash 00_preflight.sh
```

看输出最后一行的三件事：

| 输出 | 含义 | 走哪条 |
|---|---|---|
| `int4=yes` | 权重还在 | **A 直接起**（约 2 分钟） |
| `int4=no` + `venv=yes` | 只缺权重 | **B 下载 + 打补丁**（约 1 小时） |
| `venv=no` | 连 SGLang 都没有 | **C 装环境**（约 15 分钟） |

---

## A 权重齐全：直接起

一行搞定（这就是生产原命令，58 个 token 与备份脚本逐字一致）：

```bash
mkdir -p /data/logs
export CUDA_HOME=/opt/venv-sglang/lib/python3.12/site-packages/nvidia/cu13
export PATH=/opt/venv-sglang/bin:$CUDA_HOME/bin:$PATH
export TORCHINDUCTOR_CACHE_DIR=/data/torchinductor TRITON_CACHE_DIR=/data/triton
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
pgrep -f sglang.launch_server >/dev/null && echo 'engine already up' || \
  setsid nohup /opt/venv-sglang/bin/python -m sglang.launch_server --model-path /opt/models/coder390-int4-fixed --quantization compressed-tensors --served-model-name coder390 --host 127.0.0.1 --port 8000 --chat-template /opt/models/coder390-int4-fixed/chat_template.jinja --context-length 524288 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.92 --max-running-requests 16 --chunked-prefill-size 8192 --max-prefill-tokens 8192 --attention-backend flashinfer --mamba-backend flashinfer --mamba-radix-cache-strategy extra_buffer --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 84 --page-size 64 --disable-prefill-cuda-graph --cuda-graph-max-bs-decode 4 --enable-mixed-chunk --num-continuous-decode-steps 4 --reasoning-parser auto --tool-call-parser auto --watchdog-timeout 1200 --speculative-algorithm DFLASH --speculative-draft-model-path /opt/models/coder390/dflash2/DFlash2-BF16 --speculative-draft-model-quantization unquant --speculative-num-draft-tokens 12 --speculative-dflash-block-size 12 >> /data/logs/sglang.log 2>&1 < /dev/null &
```

等就绪（首次含 CUDA graph 捕获，通常 3–8 分钟）：

```bash
for i in $(seq 1 120); do ss -lntH | grep -q ':8000 ' && { echo READY; break; }; sleep 5; done
grep -m1 'max_total_num_tokens' /opt/logs/sglang.log
```

**判据**：日志里 `max_total_num_tokens` 应 ≈ 738,240；`Initialized DFLASH ... block_size=12`。

---

## B 权重：下载 → 打补丁 → 转 draft

```bash
# 1) INT4 主权重 19.44 GB + 打补丁（20_download.sh 内部调 make_int4_fixed.py）
bash 20_download.sh

# 2) draft：FP8 → BF16（A100 没有 FP8 张量核）
python3 30_prepare_draft.py \
  --src /opt/models/coder390/BF16/DFlash2-FP8 \
  --dst /opt/models/coder390/dflash2/DFlash2-BF16
```

`make_int4_fixed.py` 做四件事：
- 用 HTTP Range 从 BF16 分片里只取 **47.2 MB**（96 个张量 = 48 对），不吃整份 55 GB；
- 把 `in_proj_a + in_proj_b` 融合成 `in_proj_ba`（**N=96**，与生产一致）；
- 把分片软链进输出目录、重写 index，保证每条 index 记录都能解析到实体文件；
- 写 512K YaRN 配置（factor 2.0 / orig 262144 → 524288）并更新 `quantization_config.ignore`。

> **验证状态**（都是控制机上跑过的，不是推测）：
> - 模型目录结构自测 **11/11**（软链可解析、index 全可达、YaRN factor/ctx、ignore 正确）
> - draft 转换合成用例 **9/9**（FP8 反量化数值正确、128 分块缩放、非 128 倍数维度正确裁切、
>   `quantization_config` 正确剥离）。测试过程中修掉一个隐患：原来缩放块不够大时会静默广播报错，
>   现在直接 `sys.exit` 报出张量名和形状。
> - 转换器改成**逐张量流式写**：原版把 2.4 GB 全读进内存再复制一份（峰值约 8 GB），在这台 16 GiB 机器上有风险。

---

## C 装环境

```bash
bash 10_install.sh
```

它做四件事：建 venv → 装 `sglang==0.5.22`（会带 torch + CUDA13）→ 打 flashinfer 的 CUDA13 头文件补丁
（`cuda::maximum`/`cub::Max` 在 CUDA13 里没了，不打补丁表现为「draft graph 捕获卡住」，实际是 nvcc JIT 报错）→ 自检打印 torch/sglang 版本。

装完回到 A。

---

## 起 qapi（用户入口那层）

```bash
mkdir -p /data/logs
pgrep -f qapi_zh >/dev/null && echo 'qapi already up' || \
  setsid nohup /data/qapi/qapi_zh -listen 127.0.0.1:18080 -upstream http://127.0.0.1:8000 -model coder390 -context-length 524288 -overflow-context-length 524288 -max-slots 1 -gzip-sse on -notice-pad-bytes 1400 -wait-notice-after 3s -heartbeat 10s -trim-history-images=false -idle-warmup=false -pool-guard -brand "你是 skystar-67-helium，由自然算力计算机科技工作室提供。" -capabilities chat,completions,streaming,vision,tools,reasoning,json_mode >> /data/logs/qapi.log 2>&1 < /dev/null &
sleep 3
curl -s -o /dev/null -w 'healthz=%{http_code}\n' http://127.0.0.1:18080/healthz
```

**注意**：`/data/qapi/qapi_zh` 这个二进制是现役版本。如果丢了，告诉我 —— 它 7 MB，需要用源码重建或从旧盘拷；**不要**用 `qapi/main_zh.go` 直接 build，那份源码比二进制新，行为不一样（见 TAKEOVER §2.3）。

---

## 验收（每项都有判据）

```bash
bash 90_verify.sh
```

| 项 | 判据 |
|---|---|
| healthz | 200 |
| KV 池 | ≥ 524,288（512K 才成立） |
| 单流吞吐 | ≥ 150 tok/s（生产 212.5） |
| 流式 | 有 `[DONE]` |
| 稳定性 | 10/10 成功 |
| 公网 | `https://<GATEWAY_HOST>/healthz` 200 |

---

## 五步实验（验收过了再做，别倒过来）

**顺序是刻意的**：先拿回已知的 212，再谈优化。每一步都必须先出数，再决定下一步。

| 步 | 做什么 | 判据 | 现状（读完 IRON_RULES §7 后修正） |
|---|---|---|---|
| ① | 恢复 coder390（INT4 + DFlash b12） | code512 ≥ 200 tok/s（实测基线 212.5）；512K 不崩；池 ≈738K | **唯一可执行** |
| ② | Ornith-35B 单卡 | — | **撞否决清单**：单卡只能 GGUF 或 BF16，两者都被您明令禁止 |
| ③ | 2×A100 + DFlash 对标 470 | ≥ 400 tok/s | **本机只有 1 张卡**，做不了 |
| ④ | PolyStrata 跑 Clover | > 200 tok/s | 前提已被证伪（TAKEOVER §2.1）；且 Clover 官方只吃 BF16 69.3GB |
| ⑤ | 同口径对比 | — | 依赖 ②③④，暂不可做 |

⚠️ **结论要直说**：在拿到第二张卡、或您批准破例之前，**能做的只有 ①**。
交接文档 §6 把 ② 写成「Ornith GGUF APEX-MTP」，而 IRON_RULES §7 明写「llama.cpp / GGUF 作为交付，实测 80–100 tok/s，降级，不许再提」。
**这两者直接冲突**，我不擅自破例——②③④ 等您发话。

---

## 引擎坑（直接引用 IRON_RULES，别重踩）

| 项 | 事实 |
|---|---|
| **P3 block_size 三处必须一致** | 草稿 config 的 `dflash_config.block_size`、`--speculative-dflash-block-size`、`--speculative-num-draft-tokens` |
| | 仓库草稿训练值是 **8**，生产跑的是 **12**；不一致时 SGLang 只静默降级、吞吐腰斩 |
| | `30_prepare_draft.py` 默认已写成 12；想验证训练值就 `--block-size 8`，但启动参数必须同步改 |
| **`--cuda-graph-max-bs-decode 4`** | bs=16 捕获会卡死（4bit marlin）；bs=1 在 bs=2 时崩。4 是唯一稳的 |
| **首次请求要编译** | inductor/Triton 约 **6 分钟**（cicc/ptxas），不是死锁，别重启 |
| **chunked-prefill 8192** | 16K 实测更慢（20K 冷 10.53s vs 4.91s），100K 直接 OOM |
| **冷预填实测** | 100K 49.5s / 256K ≈205s / 512K **515s**；4bit 比 W8A8 慢 1.8× |
| **并发会拖垮单流** | C2 聚合 41.5（每请求 20.8）→ 生产 `-max-slots 1` 串行 |
| **散文很慢** | code 212 / prose 78–80（内容熵导致接受率低）→ **验收用代码题** |
| **P9 日志自检** | `grep -E 'GDN kernel dispatcher|attention backend|Capture .* graph end'`；A100 上 dispatcher 恒为 `TritonGDNKernel`，这是 P8 的物理限制，**不是故障** |

---

## 纪律（照旧）

- 启动前看 cgroup：`cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max`；>80% 先 `sync; sleep 30`，**不要连续重启**（10-30 就是这么死的：25 分钟重启 5 次，把页缓存顶爆）。
- 一次只改一个变量，改前写回滚。
- 只报实测数；HTTP 200 ≠ 可用。
