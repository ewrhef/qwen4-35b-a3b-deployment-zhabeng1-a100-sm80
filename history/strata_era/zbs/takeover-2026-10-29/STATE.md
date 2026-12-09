# 接手状态（2026-10-29 19:1x，本机实测）

## 0. 一句话

文档已全部逐字读完；**本机不是 pod**——本机无 GPU、无 /data、无 /opt/models。
pod 的真实状态我还没验证（RULES §220：未经您明确指令不得对服务器做任何操作，我一步没动）。

## 1. 本机实测事实（不是文档里的，是这台机器上的）

| 项 | 实测 | 来源 |
|---|---|---|
| 主机 | 无 GPU（nvidia-smi 不存在） | `which nvidia-smi` |
| 磁盘 | 单分区 50G，已用 36G，剩 12G | `df -h` |
| /data | **空目录**，root 所有，无挂载 | `ls /data`、`mount` |
| /opt/models | 不存在 | `ls /opt/models` |
| /opt/venv-exl、/opt/exllamav3-master | 不存在 | 同上 |
| 常驻进程 | dsh web(3080)、hermes、cloudflared api32-relay ×2、tailscaled | `ps` |
| 端口 | 仅 127.0.0.1:3080 在听；2222/8100 无 | `ss -lntp` |
| 执行通道客户端 | `/home/<USER>/zbs/tools/nx.sh` → POST https://<GATEWAY_HOST>/x/<token> | 文件内容 |
| token | `/tmp/nx_token` 存在（7 字节，2026-10-27 21:35） | `ls -la` |
| goal | **null（无 goal）** | `get_goal` |

结论：**所有"当前状态"（量化进度、/data 清单、85GB 权重、venv）都是 pod 的，本机一个都没有。**
本机只承载文档、脚本、Cloudflare 凭据与执行通道客户端。

## 2. 与文档冲突 / 需先判定的四处（按 RULES 优先级）

### 2.1 MTP 嫁接来源（RULES 优先级最高，与后续文档矛盾）
- `RULES.md` 顶部铁规：把 MTP 来源定为 **Qwen3.6-35B-A3B 是错的**；Whittle 基座是 Qwen3.8 代（`qwen4_exp`），代价已付过（白下 5.7GB + 白跑 40 分钟）。
- 但 `HR_2026-10-30.md §8` 与 `HANDOVER_NOW §5` 仍在用 `/opt/models/q36-mtp`（Qwen3.6 的两片）当 MTP 源并称"兼容性已核对"。
- `POSTMORTEM §4.1 ⑥` 也写"基座 Qwen3.6-35B-A3B 有 19 个 MTP 张量可嫁接"。
- **判定：按 RULES，现有 `/data/artifacts/mtp.safetensors` 的来源不成立**，除非重新做三项核对（cardData.base_model / config 参数一致 / 同代同架构）。这一条要用工具核实，不能凭文档。

### 2.2 PLE 行数两个互相矛盾的数字
- `HANDOVER.md §六`：真实行数是 **39,040,000**（不是 config 的 39,062,500）→ `--limit_rows 39040000 --chunk_rows 610000`
- `POSTMORTEM §4.1 ⑤`、`RULES`：chunk_rows 必须整除 **39062500 = 4×5^10** → 用 **781250**
- 两者互斥，必须现读实际权重 shape 定论。

### 2.3 量化到底跑到哪一步
- `ALL_HISTORY`：第 4 轮 30-43/43 在跑。
- `HANDOVER_NOW`（最新，19:00）：**job state 已失效，从头重跑**；qtensors 只有 2 个模块；备份里 13 个模块可用。
- 按"冲突以最新为准"：以 HANDOVER_NOW 为准，但**必须到 pod 上实测确认**，不许引用记忆。

### 2.4 本机也没有 /data，因此"一切资产放 /data"这条在本机无处可放
本机唯一持久位置就是 `/home/<USER>/zbs/`。新文件夹已建：`takeover-2026-10-29/`。

## 3. 已逐字读完的文档（全部）

`ALL_HISTORY_2026-10-30`(605) · `RULES`(523) · `OPS`(3828/68章) · `FAILURES`(194/92条) ·
`HR_2026-10-30`(297) · `HANDOVER`(199) · `HANDOVER_NOW`(208) · `POSTMORTEM`(383) ·
`POSTMORTEM_2026-10-26`(215) · `QWEN4`(1128) · `QWEN4_DAY0_RUNBOOK`(208) · `QWEN4_SWITCH`(119) ·
`BOOTSTRAP`(294) · `BASELINE`(73) · `OPTIMIZATION_LOG`(67) · `MATURE_PROXY_AUDIT`(89) ·
`RECOVERY`(59) · `RULES_2026-10-29_QWEN38_SPEED`(60) · 三份 REFLECT ·
`restore_all.sh` · `bench2.py` · `compat_matrix.py` · `eval_set.py` · `gen_one.py` · `convert_dflash_bf16.py` ·
`kit/README` · `deploy.env` · `10_install` · `20_download` · `30_prepare_model` · `40_launch` · `50_qapi` ·
`00_recover` · `05_restore_all` · `boot` · `guardian` · `nxec.py` · `dotdns.py` · `memcalc.py` ·
`envcheck` · `verify_slo` · `baseline_check` · `verify_perf` · `deploy_new_pod` · `tmux_tunnel` ·
`wsbridge.py` · `fast_rebuild` · `go.mod` · `qapi/errors_zh.go` · `qapi/warm.go`

**未读（源码，非文档）**：`main_zh.go` 三份（handover/qapi 69KB、kit 94KB、zbs/qapi 96KB，版本互不相同）、
`kit/wb3.js`、`kit/strip_test.go`、`qapi_zh.linux-amd64`(二进制)、`*.bak`。
是否要逐字读这三份 Go 源码，等您指令。

## 4. 本机可复用的真资产

```
/home/<USER>/zbs/handover/         22 个文档 + kit/(7.2M) + qapi/源码
/home/<USER>/zbs/tools/nx.sh       执行通道客户端
/home/<USER>/.cloudflared/cert.pem  Cloudflare 凭据（zone example.com / account 8c6ce701… / apiToken cfut_…）
/tmp/nx_token                         通道 token（7 字节）
```

## 5. 我没有做的事（按 RULES §220）

- 没有 ping 通道、没有连 pod、没有起/停任何服务、没有改任何生产配置。
- 只做了：读文档、建新文件夹、写新文件夹内的文件。

## 6. 活机现状（2026-10-29 11:45Z，DSH 实测）
- **当前 pod = `nb-9ef3db8e3439bb9dbf17411393ce8e79-0`**（文档里那三台是同一项目的历次容器，不是别的机器）
- 执行通道：`https://<GATEWAY_HOST>/x/5870ol`（ping 200）；本机客户端 `/home/<USER>/zbs/tools/nx.sh`
- 量化：body8.log，约 6 分钟/层，10/43；params `-b 4.0 -hb 5 -cr 64 -cc 1024 -hreg 0.01 -cpi 45`，守卫 12582912KB
- /data（30G，剩 25G）：5 份文档 + docs/PLAN_1000.md + scripts/{boot,guard_all,oomwatch,chain_all,chain_mtp}.sh + tools/(19) + work_backup(5.6G) + logs(11M)
- /opt（1.3T 空闲）：w45-bf16 85G、q36-mtp 5.7G、qwen3-06b 1.5G、venv-exl 7.3G、work_body 6.7G、exllamav3-master
- 自愈：guard_all（dotdns/x.py:2222/命名隧道，每10s）、oomwatch（30s 采样 + anon≥10G 清页缓存）、chain_all（量化完成→tokenizer→首检→PLE trellis→改名→再检）、chain_mtp（CHAIN_DONE→MTP 转换）
- **未解决**：容器重建后 pod 内无启动钩子（PID1=tini→镜像内 start-services.sh，不读 /data）→ 重建需平台 postStart 或人工粘贴 `bash /data/scripts/boot.sh`
- 实测：kernel 发射 24.8µs；40 kernel 969µs；40 kernel 一张图 771µs；40 层 Python 循环 0.006ms
- 实测修正：PLE 总行数 39,040,000（chunk_rows=610000 合法，781250 不整除）；MTP 基座 card=Qwen/Qwen3.6-35B-A3B 且 config 逐项相同
- 服务期必须设：`EXL3_NGRAM_STREAM=0`（默认 1=磁盘流式）、`EXL3_NGRAM_LOCK=1`

