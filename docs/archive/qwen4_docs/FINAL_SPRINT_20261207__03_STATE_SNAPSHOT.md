# STATE SNAPSHOT

Last updated: 2026-12-07 22:40 CST (approx.)
Phase: waiting for raw stronger-AI guidance. Production frozen.

## User constraints in force

- Stronger-AI guidance must be implemented fully, byte-for-byte.
- No unrequested simplification, substitution, or "optimization".
- No device switching and no browser use; stay on the cloud VM.
- Do not restart production/QAPI/SGLang until guidance is received.

## Project paths

- Main project directory: `/home/user/Doubao/chats/38458829649402114`
- Final-sprint memory: `/home/user/Doubao/chats/38458829649402114/FINAL_SPRINT_20261207`
- Delta package: `/home/user/Doubao/chats/38458829649402114/DELTA_VS_BUNDLE_A100_Qwen4_20261207.tar.gz`
  - size ~2.9 MB, 184 files
  - sha256 `5694b07a1fcda62612748864babfe10f8377f399d872f64b891b8332b3ac5c03`
- Bundle baseline: `/home/user/Doubao/chats/38458829649402114/BUNDLE_A100_Qwen4_20261207.tar.gz`
  - unpacked baseline: `/home/user/Doubao/chats/38458829649402114/bundle_baseline`

## Current runtime state (last observed)

- SGLang engine: running on the A100 pod, port `30000`.
- Engine mode: FP4 probe, `--kv-cache-dtype fp4_mx_block16`, `--attention-backend triton`, context 1,048,576.
- GPU memory: ~76.4 GB used; no OOM observed after the FlashInfer header fix.
- Non-greedy direct request: HTTP 200.
- QAPI relay: `/opt/qapi_zh.new`, listening `127.0.0.1:18080`, upstream `http://127.0.0.1:30000`.
- QAPI local `/readyz`: `status=ready`, `engine=up`, `pool_tokens=1048576`.
- Public `https://<GATEWAY_HOST>/v1/models`: **530 / Cloudflare error 1033**.
  - DNS CNAME: `<GATEWAY_HOST> -> af85cdcc-f253-417a-8483-d157f806399f.cfargotunnel.com`
  - qapi tunnel `<UUID>` status: `down`, 0 connections.
  - qapi tunnel remote config is correct: `<GATEWAY_HOST> -> http://127.0.0.1:18080`.
  - qapi tunnel token was retrieved and written to pod `/data/qapi_tunnel.token` (180 bytes).
  - Last connector start failed because metrics port `20242` was already in use; no DNS/config change was made.
- SSH/control tunnel `<UUID>` is healthy; its remote ingress only contains `<GATEWAY_HOST> -> ssh://localhost:22`.
- QAPI public fix is **not completed**; local QAPI is healthy.

## Cloudflare credential location

- Valid Argo/API credential found in the local handoff bundle:
  `/home/user/Doubao/chats/38458829649402114/vps/handoff_all_2026-12-06/dot_cloudflared/cert.pem`
- It contains account ID, zone ID, service key, and API token. Use it only through environment/scripts; never print token values in chat.
- Pod does not contain this API credential by default; it only has tunnel tokens under `/data/*.token`.

## Key code paths on pod

- `/opt/sglang_a100/qwen4_sm80_ops_v5.cu`, `/opt/qwen4_sm80_ops_v5.so`
- `/opt/sglang_a100/serve_mtp_1m.sh` (FP8 1M+MTP baseline)
- `/opt/sglang_a100/serve_fp4.sh` (FP4 probe, currently running)
- `/opt/sglang_a100/serve_w4a8.sh` (W4A8)
- `/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_w4a8.py`
- `/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_fast_int8.py`
- `/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`
- `/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/attention/qsa/kernel.py`
- `/opt/sglang-venv/lib/python3.11/site-packages/flashinfer/data/include/flashinfer/sampling.cuh`

## Known engine crash root cause (already fixed once)

The first non-greedy QAPI request triggered MTP verify and FlashInfer JIT for `top_p_renorm_probs`. The FlashInfer header used CUDA 13 CCCL symbols `cuda::maximum<>` / `cuda::minimum<>`, but the system JIT used CUDA 12.8 `nvcc`, producing `namespace "cuda" has no member "maximum"`. Fix was to replace those with local `MaxReduceOp/MinReduceOp` functors in `sampling.cuh` and clear the JIT cache. This fix is included in the delta package.

## Checkpoint log

- 2026-12-07 22:40 CST — memory folder created; raw guidance pending; production frozen.

## 2026-12-07 16:35 CST 最新
- QAPI: local 18080 200, public <GATEWAY_HOST> 200, /v1/models + chat OK.
- Engine: v6 FP8, HC INT8 关闭（必须 BF16 保质量），quality 16/16.
- A1 156.1/161.1 t/s; A2 MTP 164.5 t/s (accept 2.98); C16 1,249.4 (旧 HC int8轮，未复测).
- HC INT8 端到端破坏工具调用；decode-only 也失败。终版必须 QWEN4_HC_INT8=0.
- FP4 Phase3 未 Boot; Draft lm_head 共享未实现.
- Final report: Qwen4_A100_v7_FINAL.md
