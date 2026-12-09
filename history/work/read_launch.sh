set +e
echo "###### start_one.sh ######"; cat /opt/sglang_a100/start_one.sh
echo; echo "###### det_run.sh ######"; cat /opt/sglang_a100/det_run.sh
echo; echo "###### ls sglang_a100 ######"; ls -la /opt/sglang_a100 | head -40
echo; echo "###### model dirs ######"; for d in /opt/models/sglang/* /opt/models/qwen4-int8-loop3 /opt/models/qwen4-int8-w8a8; do echo "--- $d"; ls "$d" 2>/dev/null | head -12; du -sh "$d" 2>/dev/null; done
