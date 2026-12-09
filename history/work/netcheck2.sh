set +e
for tag in v0.2.27 v0.2.26; do
 for n in strata-q4-lite-0.1.74-linux-x86_64-cuda-cuda12.tar.gz strata-control-<IP>-linux-x86_64.tar.gz Strata-0.2.27-linux-x86_64.AppImage strata-feed.json SHA256SUMS.txt; do
  echo -n "$tag/$n -> "
  curl -sSL -I -m 15 -o /dev/null -w "%{http_code} len=%{size_download} ct=%{content_type}\n" "https://github.com/Niko1221/Strata/releases/download/$tag/$n" 2>&1 | tail -1
 done
done
echo "=== repo ==="
curl -sSL -m 15 -o /dev/null -w "repo=%{http_code}\n" https://github.com/Niko1221/Strata
echo "=== api ==="
curl -sSL -m 20 "https://api.github.com/repos/Niko1221/Strata/releases?per_page=5" 2>/dev/null | head -c 400; echo
echo "=== source tarball ==="
curl -sSL -m 20 -o /dev/null -w "src=%{http_code} len=%{size_download}\n" "https://github.com/Niko1221/Strata/archive/refs/tags/v0.2.27.tar.gz"
