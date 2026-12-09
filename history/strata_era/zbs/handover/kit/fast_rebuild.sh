#!/bin/bash
# 20 分钟极速重建：并发做「装环境」与「下模型」，然后起服务
set -u
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=1
REPO="nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2"
M=/opt/models/coder390
LOG=/data/logs/rebuild
mkdir -p "$LOG" "$M" /opt/venv-sglang

echo "[$(date -u +%H:%M:%S)] start" > "$LOG/main.log"

# 1) 并行：下模型（占大头）
( /opt/venv-sglang/bin/python - <<PY 2>&1 | tee -a "$LOG/dl.log"
from huggingface_hub import snapshot_download
snapshot_download("$REPO", local_dir="$M/_dl", allow_patterns=["INT8/W8A8/*","BF16/DFlash2-FP8/*","*tokenizer*","*.json"], max_workers=16)
PY
echo DONE_MODEL >> "$LOG/flag_model" ) &

# 2) 并行：装环境
( python3 -m venv --system-site-packages /opt/venv-sglang 2>/dev/null || virtualenv /opt/venv-sglang
  /opt/venv-sglang/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip
  /opt/venv-sglang/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple \
      torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130 2>&1 | tail -3
  /opt/venv-sglang/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple \
      "sglang[all]==0.5.22" 2>&1 | tail -3
  echo DONE_ENV >> "$LOG/flag_env" ) &

wait
echo "[$(date -u +%H:%M:%S)] both done" >> "$LOG/main.log"
