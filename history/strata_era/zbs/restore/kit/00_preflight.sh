#!/bin/bash
# 只读体检：新机器到手第一件事。不改任何东西。
#   bash 00_preflight.sh
set -u
echo '## host'
hostname; uname -m; echo "cpu=$(nproc)"; free -g | sed -n 2p
df -h / /opt /data 2>/dev/null | tail -n +2
echo '## gpu'
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>&1 | head -8
echo '## paths'
for p in /opt/models /opt/venv-sglang /data/scripts /data/qapi /data/logs; do
  if [ -e "$p" ]; then echo "  OK      $p"; else echo "  MISSING $p"; fi
done
echo '## models'
ls /opt/models 2>/dev/null || echo '  (no /opt/models)'
echo '  -- coder390-int4-fixed:'
ls /opt/models/coder390-int4-fixed 2>/dev/null | head -12 || true
echo '  -- dflash draft:'
ls /opt/models/coder390/dflash2 2>/dev/null || true
echo '## venv'
if [ -x /opt/venv-sglang/bin/python ]; then
  /opt/venv-sglang/bin/python -c 'import sglang,torch;print("  sglang",sglang.__version__,"torch",torch.__version__,"cuda",torch.cuda.is_available(),torch.cuda.device_count())' 2>&1 | tail -2
else echo '  MISSING venv'; fi
echo '## qapi'
ls -la /data/qapi/qapi_zh /opt/qapi/qapi_zh /root/qapi_zh 2>&1 | head -4
echo '## tunnel'
ls -l /data/scripts/*tunnel*.token /root/*tunnel*.token 2>/dev/null | head -4 || echo '  (no token files)'
command -v cloudflared || echo '  (no cloudflared)'
echo '## ports'
ss -lntp 2>/dev/null | grep -E ':(8000|18080|2222) ' || echo '  none listening'
echo '## cgroup'
cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.current 2>/dev/null | paste - - 2>/dev/null || echo '  (no cgroup v2 files)'
echo '## net'
curl -s -o /dev/null -w '  hf-mirror:%{http_code}\n' -m 10 https://hf-mirror.com || echo '  hf-mirror unreachable'
curl -s -o /dev/null -w '  cloudflare-api:%{http_code}\n' -m 10 https://api.cloudflare.com || true
echo '## summary'
GPU=$(nvidia-smi -L 2>/dev/null | wc -l)
echo "  gpus=$GPU  venv=$([ -x /opt/venv-sglang/bin/python ] && echo yes || echo no)  int4=$([ -d /opt/models/coder390-int4-fixed ] && echo yes || echo no)  qapi=$([ -x /data/qapi/qapi_zh ] || [ -x /opt/qapi/qapi_zh ] && echo yes || echo no)"
