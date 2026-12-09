set +e
echo "=== /opt/models/qwen4-q4 ==="; ls -la /opt/models/qwen4-q4 | head -30
echo "=== /opt/models/qwen4-sgl ==="; ls -la /opt/models/qwen4-sgl | head -10
echo "=== /opt/models/qwen4-int8-w8a8 ==="; ls -la /opt/models/qwen4-int8-w8a8 | head -10
echo "=== tarball test ==="; for f in /opt/eng/strata-q4lite.tar.gz /opt/eng/terminal-v0227.tar.gz; do echo "--- $f"; gzip -t "$f" 2>&1 | head -3; tar -tzf "$f" 2>/dev/null | head -5; echo "entries=$(tar -tzf "$f" 2>/dev/null | wc -l)"; done
echo "=== /opt/sglang-loopus ==="; find /opt/sglang-loopus -maxdepth 3 | head -20
echo "=== recover dir on control? ==="; ls -la /data/control/post_recover_20261206 2>/dev/null | head -20
echo "=== disk ==="; df -h / /data
echo "=== python/pip ==="; /opt/conda/bin/python -V 2>&1; ls /usr/local/cuda* 2>/dev/null | head
echo "=== nvcc ==="; which nvcc gcc cmake ninja 2>&1
