# Strata / SC117 A100 80G 最终交付（512K 动态 KV）

**状态：已上线，512K 动态 KV，质量 16/16，公网 qapi 200。**

## 入口

- 公网 qapi：`https://<GATEWAY_HOST>`
  - `GET /healthz` → 200
  - `GET /readyz` → `{"context":524288,"engine":"up","model":"qwen3.8-flash-iq3s","status":"ready"}`
  - `GET /v1/models` → `qwen3.8-flash-iq3s`，context 524288
  - OpenAI：`POST /v1/chat/completions`（stream/tools）；Anthropic：`POST /v1/messages`
- 本机：Strata `127.0.0.1:8000`，qapi `127.0.0.1:18080`
- qapi 隧道：`cf_h2.yml`（5 conn）+ `cf_quic.yml`（7 conn），supervisor 在跑；控制隧道未动。

## 最佳版本（当前生产）

**512K + per-slot 动态 KV（vLLM/SGLang 式按需）+ fused prefill + batch4**

- 引擎：Strata **0.1.57**（sm_80 自编，`-DSTRATA_MMQ_TAB=ON`，CUDA 12.6）
  - 二进制：`/opt/src/Strata-kvgrow/build-sm80/strata`（**kv-grow+batch backport**；不是 <IP>）
  - 备份：`/data/control/strata_final/bin-kvgrow/`
- 模型：SC117 IQ3_S shard1 55,063,448,064B + shard2 28,800,138,432B，MTP `strata/rt`
- pack：`/opt/strata/packs/sc117_iq3_s`（1.5GB，`/data/control/strata_final/pack` 备份）
- 运行配置：`/data/tools/strata_kit/strata-sc117-kvgrow-512k.json` + `run_strata_best.sh`
  - `--max-context 524288 --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144`
  - `--kv-grow --batch 4 --batch-mtp`（每 slot 虚拟连续、物理按 4K-cell chunk 按需增长）
  - `--expert-profile /opt/strata/expert-profile.bin`（24,576 对）+ `--expert-cache auto` + `--vram-reserve-mib 4096`
  - `--mtp strata/rt --spec 6 --spec-min-p 0.70`、`--kv int8`、`--mmap-experts --pcie-frac 0`、`--ple-io direct --ple-inflight 512`、`--prefill auto:32768`
  - `STRATA_PF_FUSED=1`（关键：fused int8 prompt experts，质量 16/16）
  - `STRATA_KV_GROW_FLOOR=24575`（只留 1 个可借专家槽，K/V 先吃 free VRAM）
  - `STRATA_PREFILL_CPU_SHARE=0`；MMQ_DIRECT/GRAPH_PRIO/MMVQ_IL_PF/GDN_TC/PF_FUSED_WS/NT/BATCH/QSA_SPLIT_ATTN/HC_Q8/PLE_COMPACT/EMBED_VRAM/DEQUANT_SIDE 全开
- 驻留：**24,576/24,576 专家在 VRAM**（47,968MiB）；free **21,919MiB**；`file_blobs=0`、`ram_blobs=0`；KV 动态按会话增长，不预占 512K。

## 实测

| 场景 | 结果 |
|---|---|
| 4×90K cold（fused, batch4） | 总 **28.59s**，TTFT 2.1–16.8s，engine 37–92 tok/s |
| 8×90K（batch8 备选） | 总 **43.46s**，质量 16/16；decode 8×8K/256 聚合 95.5 tok/s |
| 4×8K/256 decode（batch4） | 聚合 **99.8 tok/s**，单请求 32.5–37.6 |
| 4×256（262K，batch4） | 聚合 **150.9 tok/s** |
| 单流 decode | **170–194 tok/s** |
| **512K needle** | **498,043 tokens，cold prefill 108.1s（≈4,608 tok/s），decode 73.6，content `XQ-512K`，needle_ok；热缓存 TTFT 0.37s** |
| 30→40→50K 增长 | 4 路 41.75s（1M 引擎测；512K 同一调度） |
| 质量 | **16/16**（工具/Tool_choice/中文/多轮/agent `<tool_call>`/代码/数学/身份） |
| 公网 | 200；qapi 512K ready；流式/工具调用已验 |

- 1M：质量 **15/16**（并行 tool-call 格式）；1M+3×100K 压测在 647K/GPU 80GB 时仍无 OOM，但按用户决定切 512K 后中止；**1M 不作为默认**。
- batch8：8 路并发、质量 16/16，但 token 速度低于 batch4；配置为 `strata-sc117-kvgrow-512k-batch8.json` + `start_qapi_kvgrow_512k_batch8.sh`，需要 8 路时切。
- 关键否决：显式 `--prefill 32768` 冷 4×90K **67.55s**（比 auto 8192 的 28.59s 慢），保持 auto。
- 关键增益：`STRATA_PF_FUSED=1` 之前漏开；启用后 4×90K 47.32→28.59s，质量 16/16。

## 动态 KV 说明

- 每个 batch slot 的 K/V 是**虚拟连续地址**，物理按 4096-cell chunk 按需映射；slot 只按它实际 conversation 长到多少占多少。
- 初始每 slot 只映射约 0.1–0.25GiB；30K→40K→50K 或 100K 时按 chunk 增长；trim 时 chunk 还回共享 `kvg.spare` 池。
- 512K 时 free 21GB 用于动态增长和 4 路并发；不预先占满；OOM 红线由 free VRAM + floor 控制。
- 不是 vLLM 那种 block-table paged kernel，但效果上达到“共享物理 chunk + 按需增长 + 多 slot 并发”，且保留 Strata 全专家驻留/MTP。

## 启停

```bash
# 启动最佳版本（512K + fused + batch4 + kv-grow）
setsid nohup bash /data/tools/strata_kit/run_strata_best.sh \
  >> /opt/strata/logs/serve_best_outer.log 2>&1 &

# qapi 512K / 4 槽
bash /data/tools/strata_kit/start_qapi_kvgrow_512k.sh

# qapi 隧道
setsid nohup bash /data/tools/strata_kit/qapi_tunnel_supervise.sh \
  >> /data/logs/qapi_tunnel_supervisor.log 2>&1 &

# 验证
curl -sS http://127.0.0.1:8000/v1/status
curl -sS http://127.0.0.1:18080/readyz
curl -sS -o /dev/null -w '%{http_code}\n' https://<GATEWAY_HOST>/healthz
```

停止：`kill $(cat /opt/strata/logs/serve_strata.pid)`、`kill $(cat /data/logs/qapi_strata.pid)`，再停 `qapi_tunnel_supervise.sh` 及其 cloudflared 子进程。

## 回滚

- 回滚到 **未打补丁的 0.1.57 262K batch4**：停当前；用 `/opt/strata/build-sm80/strata` + `strata-sc117-batch4.json`（`BUILD=/opt/strata/build-sm80`）启动；qapi `start_qapi_batch4.sh`。
- 更低回滚：停 Strata/qapi/隧道；当前无生产 llama 服务，llama.cpp 未保留二进制，需要另建。
- 旧 qapi 已被替换；控制隧道未动。

## 产物

- Pod 持久化：`/data/control/strata_final/`
  - `bin-kvgrow/`（patched 0.1.57 + lib + BUILD.json）
  - `configs/`（512K/1M/batch8/qapi/run_best 等）
  - `pack/`（1.5GB）
  - `results-kvgrow/`（quality/needle/bench/test logs）
  - `HANDOFF.md`、`MANIFEST-kvgrow.sha256`
- 控制机：`/home/<USER>/zbs/STRATA_FINAL_HANDOFF.md`、`本会话主文档.md`、`strata_rebuild/`
- 模型 shards 仍在 `/opt/models/qwen3.8-flash-iq3s-sc117/`（84GB，未复制到 30GB 的 `/data`）

## 注意

- 这是 **closed PR #1231/#1232 的 0.1.57 backport**，不是官方合并版；F.11–F.13 有完整 A/B/质量记录。
- 1M 质量 15/16、1M+3×100K 未完成；默认 512K 是质量/上下文/速度的平衡。
- PLE 28.8GB 仍在 `/opt` SSD，走 `--ple-io direct`；16GB RAM 未用于 KV。
- 64 活跃并发仍不支持（Strata 单卡最多 8 slot）；需要 vLLM/SGLang/多卡或共享池分支。
