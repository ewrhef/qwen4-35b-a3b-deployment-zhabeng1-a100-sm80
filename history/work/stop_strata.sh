set +e
echo "=== fetch_all procs ==="; pgrep -af 'fetch_all[.]sh' | head
for p in $(pgrep -f 'fetch_all[.]sh'); do kill -TERM $p 2>/dev/null; done
pkill -f 'curl .*strata-q4-lite-0.1.75' 2>/dev/null
sleep 2
echo "=== after ==="; pgrep -af 'fetch_all[.]sh|curl.*strata-q4' | head
echo "=== dl dir ==="; ls -la /opt/dl 2>/dev/null | head
echo "=== gpu ==="; nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "=== sglang procs ==="; pgrep -af 'sglang' | head -3
echo "=== ports ==="; (ss -lntp 2>/dev/null || netstat -lntp 2>/dev/null) | head -8
echo "=== sglang install ==="; ls /opt/sglang-venv/bin/python && /opt/sglang-venv/bin/pip list 2>/dev/null | grep -iE "sglang|torch|triton|sgl-kernel" 
