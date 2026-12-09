#!/bin/bash
# 远程引导：一条命令把「空机器 -> 服务起来」跑完，分阶段、可重入。
#
#   bash bootstrap_remote.sh all      # 依次跑 env -> weights -> build -> launch
#   bash bootstrap_remote.sh env      # 只跑某一阶段（可反复跑，已完成的会跳过）
#   bash bootstrap_remote.sh status   # 看每阶段到底完成了没有
#
# 设计原则（针对这台机器）：
#   - memory.max = 16 GiB，和 10-30 死机时同一限制 -> 启动只做一次，绝不 loop 重启
#   - /data 只有 30G 且是网络盘 -> 权重/缓存全落 /opt
#   - 控制台可能是 sh -> 所有脚本用 bash 显式调用
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
. "$D/deploy.env"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/bootstrap.log"
log() { local m; m="[$(date -u +%FT%T)] $*"; { echo "$m" >> "$LOG"; } 2>/dev/null || true; echo "$m"; }
have_sglang() { [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -c 'import sglang' >/dev/null 2>&1; }
have_int4() { [ -f /opt/models/coder390/INT4/W4A16/model.safetensors ]; }
have_draft_src() { [ -f /opt/models/coder390/BF16/DFlash2-FP8/model.safetensors ]; }
have_model() { [ -f "$MODEL_DIR/model.safetensors.index.json" ] && [ -f "$MODEL_DIR/patch_bf16.safetensors" ]; }
have_draft() { [ -f "$DRAFT_PATH/model.safetensors" ]; }
engine_up() { ss -lntH 2>/dev/null | grep -q ":$PORT "; }

phase_env() {
  if have_sglang; then log 'env: already done, skip'; return 0; fi
  log 'env: installing (venv + sglang 0.5.22 + flashinfer patch)'
  "$D/10_install.sh" || { log 'env: FAILED'; return 1; }
  log 'env: done'
}

phase_weights() {
  if have_int4 && have_draft_src; then log 'weights: already present, skip'; return 0; fi
  log 'weights: downloading INT4 19.44G + draft 2.41G'
  "$D/20_download.sh" || { log 'weights: FAILED'; return 1; }
  log 'weights: done'
}

phase_build() {
  if ! have_int4; then log 'build: INT4 weights missing, run weights first'; return 1; fi
  if have_model; then
    log 'build: model dir already built, skip'
  else
    log 'build: rebuilding INT4 fixed model dir (47.2 MB BF16 patch)'
    "$VENV/bin/python" "$D/make_int4_fixed.py" \
      --base /opt/models/coder390/INT4/W4A16 --out "$MODEL_DIR" --apply || { log 'build: FAILED'; return 1; }
  fi
  if have_draft; then
    log 'build: draft already converted, skip'
  else
    log 'build: dequantizing draft FP8 -> BF16'
    "$VENV/bin/python" "$D/30_prepare_draft.py" \
      --src /opt/models/coder390/BF16/DFlash2-FP8 --dst "$DRAFT_PATH" || { log 'build: draft FAILED'; return 1; }
  fi
  log 'build: done'
}

phase_launch() {
  if engine_up; then log 'launch: engine already listening, skip'; return 0; fi
  local cur max pct
  cur=$(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo 0)
  max=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo 0)
  pct=0; [ "$max" -gt 0 ] 2>/dev/null && pct=$((cur*100/max))
  log "launch: memory ${cur}/${max} (${pct}%)"
  if [ "$pct" -ge 80 ]; then
    log 'launch: memory above 80%, syncing and waiting 30s before start'
    sync; sleep 30
  fi
  log 'launch: starting engine ONCE (no restart loop)'
  "$D/40_launch.sh" || { log 'launch: FAILED - read the log, do NOT loop restart'; return 1; }
  log 'launch: engine up'
}

phase_qapi() {
  if [ ! -x "$QAPI_BIN" ]; then log 'qapi: binary missing at '"$QAPI_BIN"; return 1; fi
  "$D/50_qapi.sh" || { log 'qapi: FAILED'; return 1; }
  log 'qapi: done'
}

phase_status() {
  log '--- status ---'
  log "venv+sglang : $(have_sglang && echo yes || echo NO)"
  log "INT4 weights: $(have_int4 && echo yes || echo NO)"
  log "draft source: $(have_draft_src && echo yes || echo NO)"
  log "model dir   : $(have_model && echo yes || echo NO) ($MODEL_DIR)"
  log "draft BF16  : $(have_draft && echo yes || echo NO) ($DRAFT_PATH)"
  log "engine      : $(engine_up && echo up || echo down) (:$PORT)"
  log "qapi bin    : $([ -x "$QAPI_BIN" ] && echo yes || echo NO) ($QAPI_BIN)"
  log "disk /opt   : $(df -h /opt 2>/dev/null | awk 'NR==2{print $4" free"}')"
  log "memory      : $(cat /sys/fs/cgroup/memory.current 2>/dev/null)/$(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
}

case "${1:-status}" in
  all)
    phase_status
    phase_env || exit 1
    phase_weights || exit 1
    phase_build || exit 1
    phase_launch || exit 1
    phase_status
    log 'ALL DONE - now run 90_verify.sh'
    ;;
  env) phase_env ;;
  weights) phase_weights ;;
  build) phase_build ;;
  launch) phase_launch ;;
  qapi) phase_qapi ;;
  verify) "$D/90_verify.sh" ;;
  status) phase_status ;;
  *) echo "usage: $0 {all|env|weights|build|launch|qapi|verify|status}"; exit 2 ;;
esac
