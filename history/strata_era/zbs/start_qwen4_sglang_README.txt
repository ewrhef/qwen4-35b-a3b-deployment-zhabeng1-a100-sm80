Qwen4-35B-A3B SGLang A100 task

Startup command:
  sed -i 's/\r$//' start_qwen4_sglang.sh && bash start_qwen4_sglang.sh

Requires persistent /data/cloudflared and /data/control/control.token.
Fixed tunnel ingress is already SSH 22.
SGLang: 1M context, max-running-requests 2, FP8 KV, MTP depth 2.
Do NOT kill the main sleep loop, sshd or cloudflared.
