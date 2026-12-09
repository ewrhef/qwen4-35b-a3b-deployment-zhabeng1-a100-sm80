#!/bin/bash
set -u
# V11.1 Node-Level CUDA Graph & Kernel Launch Latency Profiler (`nsys --cuda-graph-trace=node`)
# Purpose:
#   Expose whether BS=1 / MTP decode genuinely replays CUDA Graphs or drops to eager,
#   count per-step cudaGraphLaunch vs cudaLaunchKernel calls, and measure node-level
#   GPU kernel latencies (diagnosing SM80 ~700 launches/step fixed floor vs v7->V10 regression).
#
# Usage:
#   1) Attach/launch mode (wraps a fresh SGLang server launch + captures steady decode):
#        TAG=a1_nomtp ALG=none MODE=launch_and_capture bash /opt/sglang_a100/profile_nsys_v11_1.sh
#        TAG=a2_mtp   ALG=NEXTN MODE=launch_and_capture bash /opt/sglang_a100/profile_nsys_v11_1.sh
#   2) Summary-only on an existing .nsys-rep:
#        REP=/opt/logs/nsys_a1_nomtp.nsys-rep MODE=stats bash /opt/sglang_a100/profile_nsys_v11_1.sh
#   3) Interactive CUDA Profiler API window on running server (start_profile -> generate -> stop_profile):
#        MODE=guide bash /opt/sglang_a100/profile_nsys_v11_1.sh

TAG=${TAG:-v11_1}
MODE=${MODE:-guide}
ALG=${ALG:-none}
DURATION=${DURATION:-25}
CAPTURE_DELAY=${CAPTURE_DELAY:-90}
OUT_PREFIX=${OUT_PREFIX:-/opt/logs/nsys_${TAG}}
REPORT_TXT=/opt/logs/nsys_v11_1_${TAG}.txt
REP=${REP:-${OUT_PREFIX}.nsys-rep}
PORT=${PORT:-30000}

mkdir -p /opt/logs /tmp/sgl_prof

NSYS_BIN=$(command -v nsys || true)
if [ -z "$NSYS_BIN" ] && [ -x /opt/nvidia/nsight-systems/bin/nsys ]; then
  NSYS_BIN=/opt/nvidia/nsight-systems/bin/nsys
fi
if [ -z "$NSYS_BIN" ]; then
  NSYS_BIN=$(find /usr/local /opt -maxdepth 5 -type f -name nsys 2>/dev/null | head -n1 || true)
fi

if [ -z "$NSYS_BIN" ]; then
  echo "[WARN] nsys binary not found on Pod."
  echo "  Install/locate Nsight Systems (e.g. apt-get install -y nsight-systems-cli or check /usr/local/cuda-12.8/bin)."
  echo "  Until nsys is installed, run WITH SGLang graph capture profiler enabled:"
  echo "    PROFILE_CUDA_GRAPH=1 bash /opt/sglang_a100/serve_v11_humming_prod.sh"
  echo "    /opt/sglang-venv/bin/python /opt/sglang_a100/diag_v11_profiler.py --profile --bs 1 --steps 5"
  exit 2
fi

summarize_rep() {
  local rep_file="$1"
  [ -f "$rep_file" ] || { echo "[ERROR] Missing report: $rep_file" >&2; return 1; }
  {
    echo "=== V11.1 NSYS Node-Level Summary: $rep_file ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ==="
    echo ""
    echo "--- [1] CUDA Runtime API Summary (check cudaGraphLaunch vs cudaLaunchKernel) ---"
    "$NSYS_BIN" stats --report cuda_api_sum --format table "$rep_file" 2>&1 || true
    echo ""
    echo "--- [2] CUDA GPU Kernel Summary (Top 40 by Total Time) ---"
    "$NSYS_BIN" stats --report cuda_gpu_kern_sum --format table "$rep_file" 2>&1 | head -n 55 || true
    echo ""
    echo "--- [3] Graph Launch vs Eager Launch Quick Ratio ---"
    "$NSYS_BIN" stats --report cuda_api_sum --format csv "$rep_file" 2>/dev/null | awk -F',' '
      /cudaGraphLaunch|cudaLaunchKernel|cudaStreamSynchronize|cudaDeviceSynchronize/ { print "  " $0 }
    ' || true
  } | tee "$REPORT_TXT"
  echo "[NSYS_SUMMARY_SAVED] $REPORT_TXT"
}

if [ "$MODE" = "stats" ]; then
  summarize_rep "$REP"
  exit $?
fi

if [ "$MODE" = "launch_and_capture" ]; then
  echo "[NSYS] Stopping prior server and launching SGLang under nsys --cuda-graph-trace=node (ALG=$ALG, delay=${CAPTURE_DELAY}s, dur=${DURATION}s)..."
  for p in $(pgrep -f 'python -m sglang[.]launch_server' 2>/dev/null || true); do kill -TERM "$p" 2>/dev/null || true; done
  sleep 3
  for p in $(pgrep -f 'sglang::|python -m sglang[.]launch_server' 2>/dev/null || true); do kill -9 "$p" 2>/dev/null || true; done
  rm -f "${OUT_PREFIX}.nsys-rep" "${OUT_PREFIX}.sqlite"

  # Launch nsys wrapping k2r_v11 in timed delay window covering steady-state workload
  PROFILE_CUDA_GRAPH=1 ALG="$ALG" TAG="nsys_${TAG}" \
    "$NSYS_BIN" profile \
      --trace=cuda,nvtx,osrt \
      --cuda-graph-trace=node \
      --delay="$CAPTURE_DELAY" \
      --duration="$DURATION" \
      --force-overwrite=true \
      -o "$OUT_PREFIX" \
      bash /opt/sglang_a100/k2r_v11.sh > "/opt/logs/nsys_wrap_${TAG}.log" 2>&1 &
  NSYS_PID=$!

  echo "[NSYS] Waiting for http://127.0.0.1:${PORT}/health ..."
  READY=0
  for i in $(seq 1 48); do
    sleep 5
    if [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:${PORT}/health)" = "200" ]; then
      READY=1
      break
    fi
  done
  if [ "$READY" != "1" ]; then
    echo "[ERROR] Server did not become healthy during nsys capture; check /opt/logs/nsys_wrap_${TAG}.log" >&2
    tail -n 30 "/opt/logs/nsys_wrap_${TAG}.log" >&2 || true
    kill -TERM "$NSYS_PID" 2>/dev/null || true
    exit 1
  fi

  echo "[NSYS] Running BS=1 steady-state 128-token warmup + capture decode requests..."
  /opt/sglang-venv/bin/python - "$PORT" <<'PY'
import json, sys, time, urllib.request
base = f"http://127.0.0.1:{sys.argv[1]}"
def req(n=128):
    payload = {"input_ids": list(range(100, 356)), "sampling_params": {"temperature": 0.0, "max_new_tokens": n, "ignore_eos": True}}
    r = urllib.request.Request(base + "/generate", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as resp:
        resp.read()
for k in range(6):
    req(128)
    time.sleep(0.5)
PY
  wait "$NSYS_PID" || true
  if [ -f "$REP" ]; then
    summarize_rep "$REP"
  else
    echo "[WARN] $REP not found after nsys wait; check /opt/logs/nsys_wrap_${TAG}.log" >&2
    exit 1
  fi
  exit 0
fi

# Default: clear operator guide showing exact commands for BS=1 (no MTP) and A2 (MTP)
cat <<EOF
[nsys detected]: $NSYS_BIN
Run these two commands to obtain true node-level CUDA Graph traces:
  1) Baseline BS=1 (no MTP):
     TAG=a1_nomtp ALG=none MODE=launch_and_capture bash /opt/sglang_a100/profile_nsys_v11_1.sh
  2) Speculative A2 (MTP):
     TAG=a2_mtp ALG=NEXTN MODE=launch_and_capture bash /opt/sglang_a100/profile_nsys_v11_1.sh
  3) Inspect saved report anytime:
     REP=/opt/logs/nsys_a1_nomtp.nsys-rep TAG=a1_nomtp MODE=stats bash /opt/sglang_a100/profile_nsys_v11_1.sh
EOF
