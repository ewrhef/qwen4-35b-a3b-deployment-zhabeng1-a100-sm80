set +e
echo "=== /opt/dl ==="; ls -la /opt/dl 2>/dev/null
echo "=== /opt/terminal* ==="; ls -la /opt/terminal* 2>/dev/null | head -20
echo "=== find server.py ==="; find /opt -maxdepth 4 -name "server.py" -path "*serve*" 2>/dev/null | head
echo "=== find strata binary ==="; find /opt -maxdepth 3 -name "strata" -type f 2>/dev/null | head -5
echo "=== /opt/strata ==="; ls -la /opt/strata 2>/dev/null
echo "=== config json present? ==="; ls -la /opt/*.json 2>/dev/null; cat /opt/strata_qwen4_loop3_80g.json 2>/dev/null | head -60
echo "=== model dirs ==="; du -sh /opt/models/qwen4-q4/* 2>/dev/null; ls -la /opt/models/qwen4-q4/UD-Q4_K_XL /opt/models/qwen4-q4/MTP
echo "=== qwen4-strata loop adapter ==="; ls -la /opt/models/qwen4-strata 2>/dev/null; ls -la /opt/models/qwen4-q4/pack-trunk40 /opt/models/qwen4-q4/mtp-rt 2>/dev/null | head -12
