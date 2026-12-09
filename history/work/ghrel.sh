set +e
curl -sSL -m 30 "https://api.github.com/repos/Niko1221/Strata/releases?per_page=10" > /tmp/rel.json 2>/dev/null
python3 - <<'PY'
import json
d=json.load(open('/tmp/rel.json'))
for r in d:
    print("TAG:", r['tag_name'], "|", r.get('name'), "|", r.get('published_at'), "| prerelease:", r.get('prerelease'))
    for a in r.get('assets', []):
        print("   ", a['name'], a['size'], a['browser_download_url'])
    print()
PY
