#!/bin/bash
# baseline_check.sh — 基线指纹比对（不依赖清单记忆）
#
# 原理：把「已验证正常」的全部状态录成指纹（--save），
#       以后每次运行都与指纹逐行比对；任何偏离都报出来，
#       即使这个偏离项不在任何人的清单里。
#
# 用法:
#   bash baseline_check.sh           # 比对（有差异 = 失败）
#   bash baseline_check.sh --save    # 当前状态被确认为好，存为新指纹
FP=/data/scripts/baseline_fingerprint.txt
TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT

sha() { [ -f "$1" ] && sha256sum "$1" | cut -c1-16 || echo "MISSING"; }
get() { curl -s -m 5 "$1" 2>/dev/null; }

# ---- 采集当前状态（只采机器可读的事实，不依赖人工判断）----
{
  echo "engine_args=$(tr '\0' '\n' < /proc/$(pgrep -f '[s]glang.launch_server' | head -1)/cmdline 2>/dev/null | grep '^--' | sort | tr '\n' ' ' | sha256sum | cut -c1-16)"
  echo "supervise_sha=$(sha /data/scripts/supervise.sh)"
  echo "runzh_sha=$(sha /data/scripts/run_zh.sh)"
  echo "qapi_bin_sha=$(sha /data/qapi/qapi_zh)"
  echo "draft_block=$(python3 -c "import json;print(json.load(open('/opt/models/coder390/dflash2/DFlash2-BF16/config.json'))['dflash_config']['block_size'])" 2>/dev/null)"
  echo "model_files=$(ls /opt/models/coder390/INT8/W8A8-512k/*.safetensors 2>/dev/null | wc -l)"
  echo "pool=$(get http://127.0.0.1:18080/status | grep -oE '"pool_tokens":[0-9]+' | cut -d: -f2)"
  echo "context=$(get http://127.0.0.1:18080/status | grep -oE '"context":[0-9]+' | cut -d: -f2)"
  echo "cf_quic=$(grep -c 'Registered tunnel connection' /data/logs/cf_quic.log 2>/dev/null)"
  echo "cf_h2=$(grep -c 'Registered tunnel connection' /data/logs/cf_h2.log 2>/dev/null)"
  echo "procs=$(for p in sglang.launch_server qapi_zh guardian.sh cloudflared wsbridge.py; do printf '%s:%s ' $p $(pgrep -cf "[$([ ${p:0:1} = ${p:0:1} ] && echo ${p:0:1} | tr a-z A-Z)])${p:1}" 2>/dev/null || echo 0); done)"
  echo "listen=$(ss -lnt 2>/dev/null | awk 'NR>1{print $4}' | grep -oE '[0-9]+$' | sort -n | tr '\n' ',')"
  echo "gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr -d ' ')"
  echo "brand=$(curl -s -m 25 -X POST http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"skystar-67-helium","messages":[{"role":"user","content":"who are you"}],"max_tokens":40,"chat_template_kwargs":{"enable_thinking":false}}' | python3 -c "import json,sys;print(json.load(sys.stdin)['choices'][0]['message']['content'][:40])" 2>/dev/null)"
} > "$TMP"

if [ "${1:-}" = "--save" ]; then
  cp "$TMP" "$FP"
  echo "已保存新指纹: $FP"
  cat "$FP"
  exit 0
fi

echo "===== 基线指纹比对 $(date -u +%H:%M:%S) ====="
if [ ! -f "$FP" ]; then
  echo "⚠️  没有指纹文件，先用 --save 建立基线"
  cat "$TMP"
  exit 2
fi

DIFF=0
while IFS='=' read -r k v; do
  cur=$(grep "^$k=" "$TMP" | cut -d= -f2-)
  if [ "$cur" != "$v" ]; then
    printf "  ❌ %-16s 指纹=%s\n%18s 当前=%s\n" "$k" "$v" "" "$cur"
    DIFF=$((DIFF+1))
  else
    printf "  ✅ %-16s %s\n" "$k" "$v"
  fi
done < "$FP"

# 新增项（指纹里没有、当前有的）
while IFS='=' read -r k v; do
  grep -q "^$k=" "$FP" || echo "  ⚠️  新增项 $k=$v"
done < "$TMP"

echo "===== 差异 $DIFF 项 ====="
[ "$DIFF" -eq 0 ] && echo "结果: 与基线完全一致" || echo "结果: 有偏离，需确认"
exit $([ "$DIFF" -eq 0 ] && echo 0 || echo 1)
