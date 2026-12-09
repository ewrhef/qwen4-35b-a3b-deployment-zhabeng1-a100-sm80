#!/bin/bash
# deploy_new_pod.sh — 从裸机到对外服务，一条命令跑完（幂等，可重复执行）
#
# 用法（在机器上）: bash /data/coder390_deploy/kit/deploy_new_pod.sh
# 每一步都先检查是否已完成，跳过已完成的步骤。
set -uo pipefail
KIT="$(cd "$(dirname "$0")" && pwd)"
cd "$KIT" || exit 1
source ./deploy.env

LOG=/data/logs
mkdir -p "$LOG" /data/scripts /data/bin

say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG/deploy.log"; }

# ---------- 0. 前置检查 ----------
say "0. 环境检查"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || { say "无 GPU，退出"; exit 1; }
df -h / | tail -1 | awk '{print "  根分区可用:", $4}'
[ -d /data ] && df -h /data | tail -1 | awk '{print "  /data 可用:", $4}'
say "  模型目标目录: $MODEL_ROOT（放 /opt，因为 /data 只有 30G）"

# ---------- 1. 依赖 ----------
if [ ! -x "$VENV/bin/python" ]; then
  say "1. 安装 venv + sglang（约 10 分钟）"
  bash "$KIT/10_install.sh" >> "$LOG/install.log" 2>&1 || { say "安装失败，看 $LOG/install.log"; exit 1; }
else
  say "1. venv 已存在，跳过"
fi

# ---------- 2. 模型 ----------
if [ ! -f "$MODEL_ROOT/$TIER/config.json" ]; then
  say "2. 下载模型（约 5-10 分钟，30GB）"
  bash "$KIT/20_download.sh" >> "$LOG/download.log" 2>&1 || { say "下载失败，看 $LOG/download.log"; exit 1; }
else
  say "2. 模型已存在，跳过"
fi

# ---------- 3. 准备（512K 配置 + 身份模板） ----------
if [ ! -f "$MODEL_ROOT/$TIER-512k/config.json" ]; then
  say "3. 生成 512K 配置与身份模板"
  "$VENV/bin/python" "$KIT/30_prepare_model.py" >> "$LOG/prepare.log" 2>&1 || { say "准备失败，看 $LOG/prepare.log"; exit 1; }
else
  say "3. 512K 配置已存在，跳过"
fi

# ---------- 4. 引擎 ----------
if curl -s -o /dev/null -m 3 "http://$HOST:$PORT/v1/models"; then
  say "4. 引擎已在运行"
else
  say "4. 启动引擎（约 5 分钟）"
  bash "$KIT/40_launch.sh" >> "$LOG/launch.log" 2>&1 || { say "启动失败，看 $LOG/launch.log"; exit 1; }
  for i in $(seq 1 40); do
    if curl -s -o /dev/null -m 3 "http://$HOST:$PORT/v1/models"; then say "  引擎就绪"; break; fi
    sleep 15
  done
fi

# ---------- 5. qapi ----------
if [ -x /data/qapi/qapi_zh ] && curl -s -o /dev/null -m 3 "http://127.0.0.1:$QAPI_PORT/healthz"; then
  say "5. qapi 已在运行"
else
  say "5. 编译并启动 qapi"
  # 有 Go 就编译，没有就用套件里的二进制
  if command -v go >/dev/null 2>&1 && [ -f /data/qapi_src/main_zh.go ]; then
    (cd /data/qapi_src && GOPROXY=off GOCACHE=/tmp/gocache go build -trimpath -ldflags "-s -w" -o /data/qapi/qapi_zh .) \
      && say "  已在本机编译" || say "  编译失败，改用预编译二进制"
  fi
  [ -x /data/qapi/qapi_zh ] || { mkdir -p /data/qapi; cp "$KIT/qapi_zh.linux-amd64" /data/qapi/qapi_zh; chmod +x /data/qapi/qapi_zh; }
  bash "$KIT/50_qapi.sh" >> "$LOG/qapi.log" 2>&1 || { say "qapi 启动失败，看 $LOG/qapi.log"; exit 1; }
  sleep 5
fi

# ---------- 6. 验证 ----------
say "6. 验证"
echo "  引擎: $(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://$HOST:$PORT/v1/models")"
echo "  qapi: $(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://127.0.0.1:$QAPI_PORT/healthz")"
echo "  /stats: $(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://127.0.0.1:$QAPI_PORT/stats")"
echo "  真实生成:"
curl -s -m 60 "http://127.0.0.1:$QAPI_PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"说四个字\"}],\"max_tokens\":20,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
  | python3 -c "import json,sys; d=json.load(sys.stdin); c=(d['choices'][0]['message'].get('content') or '').strip(); print('  输出:', repr(c[:40])); print('  判定:', '✅ 正常' if c else '❌ 空输出')" 2>/dev/null || echo "  ❌ 生成失败"

say "完成。对外还需：命名隧道 token（<GATEWAY_HOST>）或在 tmux 里跑 quick tunnel"
