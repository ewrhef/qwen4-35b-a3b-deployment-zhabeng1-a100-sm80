#!/bin/bash
# V11.2 R1 一键执行：安装 3 个新文件到 /opt/sglang_a100 并后台跑完全部 A/B
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
( cd "$HERE" && sha256sum -c MANIFEST.sha256 ) || { echo "[ABORT] MANIFEST 校验失败"; exit 1; }
install -m 755 "$HERE/serve_v6best_on_v11.sh" /opt/sglang_a100/serve_v6best_on_v11.sh
install -m 644 "$HERE/perf_v6_same_ruler.py"  /opt/sglang_a100/perf_v6_same_ruler.py
install -m 644 "$HERE/run_r1.py"              /opt/sglang_a100/run_r1.py
install -m 644 "$HERE/qwen4_humming_moe_v112.py" /opt/sglang_a100/qwen4_humming_moe_v112.py
mkdir -p /data/humming_cache
mkdir -p /opt/logs
nohup /opt/sglang-venv/bin/python -u /opt/sglang_a100/run_r1.py > /opt/logs/r1_driver_console.log 2>&1 < /dev/null &
echo "R1 已后台启动 pid=$!（预计 2–3 小时）"
echo "看进度： tail -f /opt/logs/r1_driver_console.log"
echo "结束标志：日志末尾出现 R1_RESULTS_TGZ=/opt/logs/v11_2_r1_results_*.tar.gz"
