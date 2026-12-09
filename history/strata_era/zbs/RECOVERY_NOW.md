# 当前中断与恢复（2026-10-30 19:45 UTC）

## 现状
- <GATEWAY_HOST> 与 <GATEWAY_HOST> 均返回 Cloudflare 530 / error 1033；
- 两条独立隧道同时无连接器 → 容器已停止/被回收；
- 原因：16GiB cgroup 内 anon 5.65GB + 页缓存 10.1GB + kernel 0.95GB 已 99%，我在 25 分钟内连续重启引擎 5 次，峰值越过上限触发 OOM。

## 恢复（容器重启后按顺序）
1. 检查 /opt 是否保留：`ls /opt/models/coder390-int4-fixed`、`ls /opt/models/coder390/dflash2/DFlash2-BF16`；若丢，需重新回填（/opt 为易失层）。
2. 引擎一次：`bash /data/scripts/run_c390_int4_full_env.sh > /data/logs/sglang_restore.log 2>&1 &`，等待出现 `max_total_num_tokens` 与 `Initialized DFLASH ... block_size=12`。
3. 看护：`bash /data/scripts/watchdog_guard.sh >/dev/null 2>&1 &`（会拉起 tunnel_watchdog[2 h2+3 quic] 和 engine_guard[30s, mem<88%]）。
4. qapi：`bash /data/scripts/run_qapi_c390.sh >/dev/null 2>&1 &`；校验 `curl 127.0.0.1:18080/healthz`。
5. 控制通道：`cloudflared tunnel --no-autoupdate run --token-file /data/scripts/a100_tunnel.token`（/tmp/tok 会丢，需确认 /data 下的 token）。
6. 外部验收：从您侧测 10 次 `https://<GATEWAY_HOST>/healthz` 与一次流式 `[DONE]`。

## 启动纪律（防止再次 OOM）
- 启动前看 `cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max`；>80% 先 `sync; sleep 30`，不要连续重启；
- 只启动一次，之后交给 engine_guard；
- 汇报统一 GiB + 百分比。

## 关键资产位置
- 引擎脚本：/data/scripts/run_c390_int4_full.sh + _env.sh（INT4 + DFlash b12 + parsers）；
- qapi：/data/scripts/run_qapi_c390.sh（brand/gzip on/notice 1400/wait 3s/trim-images=false/idle-warmup=false/max-slots 1）；
- 看护：/data/scripts/watchdog_guard.sh、tunnel_watchdog.sh、engine_guard.sh；
- 隧道：cf_h2.yml（http2）、cf_quic.yml（quic），token=/data/scripts/qapi_tunnel.token；控制通道 token 需在 /data 确认；
- 文档：handover/OPS.md 顶部「2026-10-31 全量修复记录」、/home/<USER>/zbs/READ_LEDGER_2026-10-31.md。
