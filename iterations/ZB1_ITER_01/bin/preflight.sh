#!/bin/bash
# T00 预检：只读
R=/data/zb1/results/ITER_01/preflight; mkdir -p $R; PY=/opt/sglang-venv/bin/python
nvidia-smi > $R/nvidia_smi.txt 2>&1
{ echo "## nproc"; nproc; echo "## free"; free -g; echo "## df"; df -h /data /opt /tmp; echo "## cgroup"; cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.events
  echo "## versions"; $PY -c "import torch,sglang;print(torch.__version__,torch.version.cuda,sglang.__version__)"
  echo "## cuda"; ls -d /usr/local/cuda* 2>&1; which nvcc 2>&1
  echo "## procs"; ps auxww | grep -E 'qapi|cloudflared|sglang|caddy|nginx' | grep -v grep
  echo "## ports"; ss -ltnp 2>/dev/null | head -40
  echo "## pip"; $PY -m pip list 2>/dev/null | grep -iE 'flash|triton|flashinfer|humming|transformers|tokenizers|torch|sglang'
  echo "## model"; ls -la /opt/models/qwen4-int8-loop2 | grep -iE 'token|vocab|merges|template|config'
  echo "## NVMe"; lsblk -d -o NAME,ROTA,SIZE,MODEL 2>/dev/null; df -h /opt/models
} > $R/env.txt 2>&1
$PY -m sglang.launch_server --help > $R/help.txt 2>&1
$PY - <<'EOF'
import json,re,subprocess,shutil
R="/data/zb1/results/ITER_01/preflight"
h=open(R+"/help.txt",errors="ignore").read()
q=lambda c:subprocess.run(c,shell=True,capture_output=True,text=True).stdout.strip()
def choices(flag):
    m=re.search(re.escape(flag)+r"\s*\{([^}]*)\}",h)
    return m.group(1) if m else None
import torch,sglang
m={"gpu_name":q("nvidia-smi --query-gpu=name --format=csv,noheader"),"nproc":int(q("nproc")),
 "cgroup_mem_max_gib":round(int(open("/sys/fs/cgroup/memory.max").read().strip())/2**30,2) if open("/sys/fs/cgroup/memory.max").read().strip().isdigit() else "max",
 "data_free_gib":round(shutil.disk_usage("/data").free/2**30,1),"sglang_version":sglang.__version__,"torch_version":torch.__version__+"+cu"+str(torch.version.cuda),
 "flag_ple_offload_backend":"--ple-offload-backend" in h,"ple_flags":sorted(set(re.findall(r"--[\w-]*ple[\w-]*",h))),
 "flag_speculative_token_map":"--speculative-token-map" in h,"reasoning_parsers":choices("--reasoning-parser") or "see help","tool_parsers":choices("--tool-call-parser") or "see help",
 "prod_health":q("curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:30000/health")}
json.dump(m,open(R+"/metrics.json","w"),ensure_ascii=False,indent=1); print(json.dumps(m,ensure_ascii=False,indent=1))
EOF
