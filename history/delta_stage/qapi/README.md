# QAPI 当前状态
- 二进制：`/opt/qapi_zh.new`，6,418,692 B。
- 监听：`127.0.0.1:18080`。
- 上游：`http://127.0.0.1:30000`。
- 模型名：`qwen4-35b-a3b-ud-q4_k_xl`；context 1,048,576；max-slots 1。
- Cloudflare 隧道：`<GATEWAY_HOST> -> 127.0.0.1:18080`；token `/opt/qapi.token`；h2/quic tunnels。
- 当前 `/readyz` 返回 `status=ready`、`engine=up`、`pool_tokens=1048576`。
启动命令：
```bash
/opt/qapi_zh.new -listen 127.0.0.1:18080 -upstream http://127.0.0.1:30000 \
 -model qwen4-35b-a3b-ud-q4_k_xl -context-length 1048576 \
 -overflow-context-length 1048576 -max-slots 1 -queue-wait 5m \
 -gzip-sse off -notice-pad-bytes 1400 -wait-notice-after 0 \
 -queue-notice-after 0 -heartbeat 10s -trim-history-images=false \
 -idle-warmup=false -warmup=false -pool-guard -default-effort high \
 -max-output-tokens 0 -min-max-tokens 0 -brand
```
