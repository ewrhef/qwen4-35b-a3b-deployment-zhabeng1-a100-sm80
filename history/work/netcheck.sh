set +e
echo "=== proxy candidates ==="
for u in "https://gh-proxy.com/https://github.com/Niko1221/Strata/releases/download/v0.2.26/strata-control-<IP>-linux-x86_64.tar.gz" \
         "https://ghfast.top/https://github.com/Niko1221/Strata/releases/download/v0.2.26/strata-control-<IP>-linux-x86_64.tar.gz" \
         "https://github.com/Niko1221/Strata/releases/download/v0.2.26/strata-control-<IP>-linux-x86_64.tar.gz" ; do
  echo -n "$u -> "
  curl -sS -I -m 12 -o /dev/null -w "%{http_code} %{size_download} %{time_total}\n" "$u" 2>&1 | tail -1
done
echo "=== hf-mirror ==="
curl -sS -I -m 12 -o /dev/null -w "%{http_code} %{time_total}\n" "https://hf-mirror.com/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-Loop.safetensors?download=true" 2>&1 | tail -1
echo "=== pypi ==="
curl -sS -I -m 12 -o /dev/null -w "%{http_code} %{time_total}\n" https://pypi.org/simple/ 2>&1 | tail -1
