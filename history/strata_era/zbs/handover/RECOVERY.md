# Pod 失联后的重建手册

## 现状（2026-10-23 08:40 起）
- 旧 Pod `nb-1259c6870b9530ad1f1f75a4222891ca-0` 已不可达（SSH 隧道 530、<GATEWAY_HOST> 530）
- Cloudflare 侧：隧道 `qapi`（`af85cdcc-…`）状态 **down，0 connector**
- 域名 `<GATEWAY_HOST>` 的 CNAME 仍指向该隧道，**只要能连上就自动恢复**

## 新 Pod 起来后（三步）

```bash
# 0. 上传套件（本地 → 新 Pod）
scp -r deploy/kit root@<新pod>:/root/kit
scp ~/.cloudflared-api32.token root@<新pod>:/root/cf_api.token   # 用于自动取隧道 token

# 1. 一键重建（装 cloudflared、取 token、装 SGLang、下模型、起服务、起隧道）
CF_API_TOKEN_FILE=/root/cf_api.token bash /root/kit/00_recover.sh

# 2. 验收
curl -s -o /dev/null -w "%{http_code}\n" https://<GATEWAY_HOST>/readyz   # 期望 200
```

## 若 /data 还在（JuiceFS 持久盘）

```bash
ls /data/coder390_deploy            # 套件、qapi 源码、评测集、OPTIMIZATION_LOG.md
cd /data/coder390_deploy/deploy/kit && bash 00_recover.sh
```

## 已知必踩的坑（都已在脚本里处理）

| 坑 | 处理 |
|---|---|
| Pod 内 pip 源不可达 | `10_install.sh` 用清华源 |
| CUDA13 下 flashinfer 编译失败 | `10_install.sh` 自动打补丁 |
| HF Xet 401 | `HF_HUB_DISABLE_XET=1` |
| DFLASH 的 n 必须等于 block | `deploy.env` 里 DRAFT_N=DRAFT_BLOCK=6 |
| chunk 32768 会 OOM | 固定 8192 |
| cloudflared 连 IPv6 边缘失败 | `--edge-ip-version 4` |
| Pod DNS 抖动导致连接器起不来 | `--dns-resolver-addrs <IP>:53` + 看护循环 |

## 重建后的验收基准（必须复测，退化即回滚）

| 指标 | 目标 |
|---|---|
| C1 decode @20K | ≥130 tok/s |
| 30K 冷首字 | ≤6 s |
| 30K 热首字 | ≤0.5 s |
| C16 总吞吐 | ≥210 tok/s |
| 公网 `/readyz` | 200 |
| 兼容性矩阵 | 15/15 |

## 当前 qapi 的关键能力（源码在 /data/coder390_deploy/main_zh.go）

- 中文错误层 + 上游原文进 `detail`
- `reasoning_effort` 归一化（max/high/full→xhigh，off/none→关思考）
- 等待提示：1.2s 抢占 SSE 头，3s 注入「**自然算力计算机科技工作室**\n算力节点已收到请求…」，12s 注入排队文案（写入 reasoning_content，正文不受影响）
- `-priority-key yulin -priority-value 10`：算力倾斜（`--disable-priority-preemption`，不杀别人请求）
- 端点白名单 + 扫描静默断连；仅监听 127.0.0.1
- 日志轮转（>200MB 滚动）
