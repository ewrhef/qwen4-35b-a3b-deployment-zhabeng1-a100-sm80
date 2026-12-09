set +e
U=https://github.com/Niko1221/Strata/releases/download/v0.2.28/strata-q4-lite-<IP>-linux-x86_64-cuda-cuda12.tar.gz
echo "=== range test 64MB ==="
curl -sSL -m 90 -r 0-67108863 -o /tmp/rng.bin -w "code=%{http_code} got=%{size_download} speed=%{speed_download} t=%{time_total}\n" "$U"
ls -l /tmp/rng.bin
echo "=== control range ==="
curl -sSL -m 60 -r 0-8388607 -o /tmp/rng2.bin -w "code=%{http_code} got=%{size_download} speed=%{speed_download}\n" "https://github.com/Niko1221/Strata/releases/download/v0.2.28/strata-control-<IP>-linux-x86_64.tar.gz"
echo "=== src tarball range ==="
curl -sSL -m 60 -r 0-4194303 -o /tmp/rng3.bin -w "code=%{http_code} got=%{size_download} speed=%{speed_download}\n" "https://github.com/Niko1221/Strata/archive/refs/tags/v0.2.28.tar.gz"
rm -f /tmp/rng*.bin
