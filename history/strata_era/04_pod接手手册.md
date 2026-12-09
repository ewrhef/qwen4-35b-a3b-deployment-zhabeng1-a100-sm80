# 04 pod 接手手册（用户指令：pod 只写接手、不传、不动）

> 写于 2026-12-06 22:2x CST。**本轮没有连接 pod、没有传任何文件、没有做任何操作。**
> 下面所有数字都来自主文档与 `HANDOFF_2026-12-06.md` 的**历史实测记录**，不是本轮复验值。
> 接手第一步请按 §4 只读核对，再决定动不动。

---

## 0. 先记住：pod 状态不确定，禁止假设

| 时间（CST） | 事件 | 依据 |
|---|---|---|
| 09:05 | 第 9 次 OOM，整机失联，`/opt` 全丢、`/data` 保留 | F.18.186/187 |
| 09:35–10:20 | 新 pod，官方 Strata 0.1.74，单实例全 80G Loop3，零编译零 OOM，验收通过 | F.18.188/189/190 |
| 11:2x | 第 10 次 OOM：SGLang 首次加载多线程读分片打穿 16 GiB cgroup，整机回收，`/opt`（176 GB）全丢 | F.18.199 |
| 11:40 起 | pod 回来，重建，转 SGLang 实验线（30000 端口），Loop3 虚拟 72 层跑通但 decode 非确定性阻断 | F.18.201–204 |
| 15:0x | 定位到 kernel 归约顺序；决定 backport 未合并 PR #37893 | F.18.204/208 |
| 21:09 / 21:19 | 控制机 SSH：一次只回 host key 警告；一次 25 s 超时（exit 124） | 本轮实测 |

⇒ **可能的三现场**：① Strata Loop3 在 8080 跑着；② SGLang 实验在 30000 跑着；③ pod 已被回收/正在重建。**用 §4 的只读检查单区分，不要凭记忆下结论。**

---

## 1. 资产清单（pod 侧路径，历史记录值）

### 1.1 Strata 生产线

| 项 | 路径 | 已知值 |
|---|---|---|
| 引擎二进制 | `/opt/strata/strata` | 517,063,408 B（官方 0.1.74 包） |
| Loop3 配置 | `/opt/strata_qwen4_loop3_80g.json` | md5 `d8fb3d6207a52d0d0bf9d856c5cc6c8d` |
| MTP 配置（vision GPU 版） | `/opt/strata_qwen4_mtp.json` | md5 `2be00de6ee4e292d19daa1f8e43ad41a` |
| MTP 配置（回滚基线，无 GPU vision） | 备份在 `/data/control/pre_auto_20261205/` | md5 `921961386edb09ad504df5eb9cd2cdab` |
| 引擎源码树 | `/opt/strata-src/terminal/` | serve 从这里起 |
| 模型 | `/opt/models/qwen4-q4/`（UD-Q4_K_XL GGUF） | ~39 GB |
| Loop adapter | `/opt/models/qwen4-strata/Qwen4-35B-A3B-Loop.safetensors` | 配置里以 `qwen4_loop=` 注入 |
| mmproj（视觉） | `/opt/models/qwen4-q4/mmproj-BF16.gguf` | vision GPU |
| vision 二进制 | `/opt/vision-gpu/bin/strata-vision` | `vision.exe` / `gpu=true` |
| qapi | `/opt/qapi_zh.new`（6,406,404 B，sha256 `a57997db…897ea`） | 18080，单实例 |
| qapi 启动脚本 | `/opt/start_qapi.sh` | `-max-output-tokens 0`、`-default-effort high`、`-max-slots 1` |
| 引擎日志 | `/data/logs/engine_child.log`、`engine_serve_restore*.log` | `/data` 是 JuiceFS，能跨回收保留 |
| qapi 日志 | `/data/logs/qapi.log` | — |
| 保频 | `gpu_spin` ×1、`gpu_guard` ×1 | 多出来的 guard 直接 kill |

### 1.2 SGLang 实验线（**不启用**，别误接生产）

| 项 | 路径 | 说明 |
|---|---|---|
| 重建脚本 | `/opt/sglang_a100/run_rebuild.sh` | venv + pip `--only-binary` + apply port + adapter sha 校验 + FP8 下载 |
| 启动脚本 | `/opt/sglang_a100/launch.sh` | `--no-ple-offload-embedding`、`enable_multithread_load:false`、自带 mem_guard |
| 度量脚本 | `/opt/sglang_a100/measure.py` | 冷 prefill（salt 打前缀缓存）、decode 首末帧、4/16 并发聚合、功耗采样 |
| 端口 | **30000** | 与生产的 8080 不冲突 |
| KV | `fp8_e5m2`（Triton sm80 不支持 e4m3） | 546,240 tokens（18 层 QSA 口径，**1M 不可用**） |
| 移植层 | `/opt/sglang_a100/qwen4_loopus_port.py`（v3，72 虚拟层） | 纯 Python，零编译 |
| QSA 替身 | `/opt/sglang_a100/qwen4_qsa_sdpa.py` | device 端 gather，图捕获安全 |
| 模型准备 | `prepare_int8_model.py`、`prepare_loop_model.py`、`patch_w8a8_int8.py` | 见 F.18.202 §2 的 6 处改动 |
| 阻断项 | decode CUDA graph 重放不 bit-stable，~12–25% 概率走错误路径 | F.18.203/204 |

### 1.3 实验件（历史，确认后才会启用）

| 件 | 位置 | 状态 |
|---|---|---|
| DFlash2 草稿层 | bin `/opt/strata-build-engine/build-q4lite/strata`（md5 `3303d193…`）、pack `/opt/models/qwen4-q4/dflash2-qwen4.pack`、config `/opt/strata_qwen4_dflash2.json` | decode +12.5%（92.1）但质量 11/16 < 14/16 → 已回滚 |
| 共享 KV 池（PR #1614 移植） | `/opt/strata-src-kvpool`（109 MB） | 池在 host pinned RAM；1M 需 ~14.6 G > 16 G cgroup → 不可用 |
| batch+Loop / 16 槽 | `/opt/strata-src-16`、`build-q4lite16`、`/opt/strata_qwen4_16slot.json` | 聚合 84.4 但输出不一致、会 non-finite |
| A/B 自愈 runner | `/opt/ab_run4.sh` + `/opt/spec_*.json` | 会停生产，用前想清楚 |

---

## 2. 关键配置要点（改之前必须知道）

1. **Loop 与 spec 不在 args 里**：`qwen4_loop=`、`qwen4_mtp_spec=3`、`loop_direct_t1=true` 由 serve 注入。改配置/回滚时这几个 key 必须保留，否则 Loop 静默消失。
2. **qapi 只许单实例**：重启前确认只有一个 `qapi_zh`；旧进程 TERM 有时杀不掉，必须 `kill -9`；否则 CF 随机命中两个实例（历史事故）。
3. **停进程不要用会匹配自己的 `pgrep -f`**：已两次自匹配误杀生产。用 `pgrep -f 'serve/server[.]py'` 取 PID 再 kill。
4. **`/data` 只放日志/备份，重资产放 `/opt`**；`/opt` 会随回收全丢，所以任何重建前先把配置/脚本拷到 `/data/control/`。
5. **pod 上永不编译**（F.18.187）：要改内核必须独立构建机，或一次性 ~40 min 停机窗口（headroom 算术成立）。

---

## 3. 基线数字（对账用，别混口径）

| 场景 | prefill (tok/s) | decode (t/s) | 备注 |
|---|---:|---:|---|
| Strata Loop3，冷 90K | **3,074** | **90.6** | F.18.189，单实例全 80G |
| Strata Loop3，冷 8K | 2,791 | — | TTFT 2.82 s（本地）/ 4.25 s（公网） |
| 180K、Loop2、200 tok | 3,091.0 | 81.9 | 12-05 复测 3,092.9 / 82.6 |
| 1M 全长（992,267 tok） | 2,201.8 | 58.4 | Loop2 |
| 180K、Loop1（违规极限） | 4,600–4,635 | 128.8–136.4 | 证明"关 Loop 也到不了 6,500/200" |
| SGLang 72 虚拟层（2,014 tok） | **6,158** | **61.1** | 图开；图关 6.28 t/s，12–25% 错 |
| 质量门 | — | — | **14/16**（markup_zh / markup_parallel 是已知失败项，**不是 16/16**） |
| vision（GPU） | — | — | 编码器 0.5 s（CPU 1.1 s）；热态 512×512 图 0.43–0.45 s |

**目标差距**：6,500/200 vs Loop3 3,074/90.6 ≈ **2.11× / 2.21×**。

---

## 4. 上手 5 分钟检查单（**全只读**）

```bash
ssh -i /home/<USER>/zbs/handoff_ssh/id_ed25519 <POD>   # 直连 22 不通，必须走 config 里的 cloudflared

# ① 谁在跑
ss -lntp | grep -E ':(8080|18080|30000)\b'
pgrep -af 'serve/server[.]py' | head -3
pgrep -af 'strata' | head -5

# ② 健康
curl -s 127.0.0.1:8080/health; echo
curl -s 127.0.0.1:18080/readyz; echo
curl -s 127.0.0.1:30000/health; echo   # 只有 SGLang 线存在时才通

# ③ 配置指纹（值必须与 §1 对得上）
md5sum /opt/strata_qwen4_loop3_80g.json /opt/strata_qwen4_mtp.json 2>/dev/null

# ④ 资源红线
awk '/^anon /{print}' /sys/fs/cgroup/memory.stat
grep -E 'oom_kill' /sys/fs/cgroup/memory.events
nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw,clocks.sm --format=csv,noheader

# ⑤ 隧道（生产口径 4 控制 / 5 h2 / 7 quic）
for p in 20241 20242 20243; do curl -s 127.0.0.1:$p/metrics | grep -E '^cloudflared_tunnel_ha_connections '; done
```

判读：8080 `loaded:true` + 30000 不存在 = Strata 生产线；30000 存在 = SGLang 实验线（生产可能被停）；两个都没有 = pod 已回收或未启动，先看 `/data/logs` 最后时间戳。

---

## 5. 启停与回滚（**唯一权威命令**，改前先备份）

### 5.1 起 Strata 8080

```bash
cd /opt/strata-src/terminal && setsid env LD_LIBRARY_PATH=/opt/strata PYTHONPATH=. \
  nohup /opt/conda/bin/python serve/server.py --engine strata \
  --config /opt/strata_qwen4_loop3_80g.json --host 127.0.0.1 --port 8080 --parallel 1 \
  > /data/logs/engine_serve_restore.log 2>&1 < /dev/null &
```
起后核对：日志出现 `loop adapter loaded (T=3 … hooks=88)`；`/health` loaded；GPU ~50 GiB；`oom_kill 0`。

### 5.2 起 qapi（单实例）

```bash
pkill -9 -x qapi_zh.new || true
bash /opt/start_qapi.sh
curl -s 127.0.0.1:18080/readyz; curl -s https://<GATEWAY_HOST>/healthz
```

### 5.3 回滚

| 目标 | 命令 |
|---|---|
| 回到 MTP 基线配置 | `cp /data/control/pre_auto_20261205/strata_qwen4_mtp.json /opt/strata_qwen4_mtp.json` 后重启 |
| 只回 vision 到 CPU | `cp /data/control/pre_gpu_vision_20261206_*.json /opt/strata_qwen4_mtp.json` 后重启 |
| 引擎二进制 | 未动，仍是 `/opt/strata/strata`（官方包），无需回滚 |
| qapi 二进制 | `cp /opt/qapi_zh.new.bak-20261206-maxfix /opt/qapi_zh.new` 后重启 |

### 5.4 起 SGLang 实验（只在明确要做时）

```bash
bash /opt/sglang_a100/launch.sh      # 自带 mem_guard，端口 30000
```
**先停 8080 腾显存**；`enable_multithread_load:false` 必须保留（F.18.199 的 OOM 根因）。

---

## 6. 已证伪清单（**别再重测**）

spec2/spec4/spec8；fp16 KV；`--prefill 16384/32768/auto`；`--ple-io mmap`（780 t/s，灾难）；`--ple-inflight 1024`；`--ple-row-cache 16M`；`--vram-reserve-mib 8192`；`--expert-cache 8192`（decode −29%）；`--kv-grow`（负优化）；`STRATA_PF_FUSED=1`（+0.04% 噪声）；`STRATA_GDN_TC`；`GRAPH_PRIO/MMVQ_IL_PF/HC_UPMIX`；`STRATA_EXPERTS_SEQ_READAHEAD`；`STRATA_STAGER_SLEEP`；DFlash2 conf 0.02/0.05；2M 上下文（compute buffer 111 GB / KV 分配失败）；16×1M（物理不可能）；`--enable-deterministic-inference`（本机 1.0.0 wheel 无此字符串）。

---

## 7. 未完成方向（按优先级）

1. **#37893 backport**（用户指定正路）：修复 `fast_topk_v2` 溢出丢候选（`topk.cu` + `kpool_topk_transform.cuh`），解决 SGLang decode 残余抖动；需编译 → 需构建机或停机窗口。
2. **轨 2（零编译对照）**：把 `kernel.py` 的 `fast_topk_v2` 换成 `torch.topk(...).indices.sort()`，判据 20/20 逐步 logprob 逐位一致。
3. **LM × Loop 集成 + LM 接 fused int8**：`prefill.cpp` 里 layer-major 被 `!loop_adapter().loaded()` 硬门挡住。
4. **Loop2 prompt 内核**：第二遍复用第一遍 QSA/attention 中间量，理论省 15–20%。
5. **decode drafter 适配**：DFlash2 在 Loop2 下接受率仅 44.5%（8K 是 97%），是 decode 冲 200 唯一有量化依据的路。
6. **SGLang 1M**：当前池 546,240 < 1,048,576；需压 mamba 池 + 抬 MF，fp8 KV 18 层 1M ≈ 17.2 GiB。

---

## 8. 纪律（违反过，别再犯）

- 无人值守 = **不停、不问**；每轮必须有可验证产出。
- 只看 `anon`；`oom_kill` 必须 0；不杀 sshd/cloudflared/控制隧道。
- 停生产 **≤3 分钟**且自动恢复；一次一变量；改前备份 + 给回滚命令 + 核对 config md5。
- 动手前**五行声明**：已读 / 依据 / 预检 / 动作 / 失败影响。
- 汇报四段：本会话做的 / 继承的 / 正在跑的 / 没做到的。**不许把继承成果说成自己的。**
- 测完当天写 F.18：日期、配置、数字、结论、回滚路径。

---

## 9. 三条阻塞决策（不解决，剩余目标不可达）

1. **独立构建机**（推荐，代价最低）；
2. 或**一次性 ~40 分钟停机编译窗口**（两台引擎都停、headroom 算术成立）；
3. 或**接受现状**（Strata Loop3：3,074/90.6、14/16），不再动引擎内核。
