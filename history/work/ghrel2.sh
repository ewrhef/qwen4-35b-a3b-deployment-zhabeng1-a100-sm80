set +e
echo "=== SUM ==="; curl -sSL -m 30 https://github.com/Niko1221/Strata/releases/download/v0.2.28/SHA256SUMS.txt | grep -E "linux-x86_64-cuda-cuda12|strata-control|AppImage|terminal|q4-lite|q4lite"
echo "=== LATEST ==="; curl -sSL -m 30 https://github.com/Niko1221/Strata/releases/download/v0.2.28/latest.json
echo; echo "=== install.sh head ==="; curl -sSL -m 30 https://github.com/Niko1221/Strata/releases/download/v0.2.28/install.sh | head -80
echo "=== release body ==="
python3 - <<'PY'
import json,urllib.request
r=json.load(urllib.request.urlopen("https://api.github.com/repos/Niko1221/Strata/releases/tags/v0.2.28",timeout=30))
print(r.get('body'))
PY
