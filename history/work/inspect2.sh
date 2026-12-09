set +e
echo "=== UPTIME ==="; cat /proc/uptime; date -u
echo "=== GPU APP PROCS ==="; nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader; echo "rc=$?"
echo "=== dmesg nvidia ==="; dmesg -T 2>/dev/null | grep -iE 'nvidia|nvrm|xid' | tail -25
echo "=== proc count ==="; ls /proc | grep -c '^[0-9]'
echo "=== newest /data/logs ==="; ls -lat /data/logs | head -12
echo "=== sglang ctl ==="; cat /opt/sglang_a100/ctl.sh
echo "=== nvidia-smi -q mem ==="; nvidia-smi -q -d MEMORY | head -20
echo "=== fuser gpu ==="; fuser -v /dev/nvidia* 2>&1 | head -20
