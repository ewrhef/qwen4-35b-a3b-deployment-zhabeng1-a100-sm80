set +e
TAG=nextn ALG=NEXTN STEPS=3 DRAFT=4 TOPK=1 bash /opt/sglang_a100/k2_restart.sh
if [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:30000/health)" = "200" ]; then
  cd /opt/sglang_a100 && timeout 200 /opt/sglang-venv/bin/python bench.py --decode-ctx 8192 --decode 400 --conc 16 --conc-ctx 8192 --conc-tokens 200 --tag k2_nextn 2>&1 | tail -8
fi
echo "=== spec log ==="; grep -iE "speculative|accept|draft" /data/logs/sglang_nextn.log | tail -8
