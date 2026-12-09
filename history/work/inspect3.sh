set +e
echo "=== PS ALL ==="; ps -ef
echo "=== sglang_det.log tail ==="; tail -60 /data/logs/sglang_det.log
echo "=== det_run.sh ==="; cat /opt/sglang_a100/det_run.sh
echo "=== start_one.sh ==="; cat /opt/sglang_a100/start_one.sh
echo "=== crontab ==="; crontab -l 2>&1 | head -20
echo "=== ls /data/logs mtime ==="; ls -la --time-style=full-iso /data/logs/sglang_det.log
