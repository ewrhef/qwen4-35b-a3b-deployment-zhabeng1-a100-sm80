#!/bin/bash
# One-shot rebuild of the SGLang 1.0.0 + LoopUS A100 stack on a fresh pod.
# NO compilation, NO parallel download+load. Memory-safe: anon monitored throughout.
#
# Layout:
#   /opt/sglang-venv                     sglang 1.0.0 + multimodal deps
#   /opt/models/qwen4-sgl/fp8            Qwen/Qwen4-35B-A3B-FP8        (60.2 GB, LoopUS base)
#   /opt/sglang-loopus/adapter           loopus_adapter.pt             (131,738,915 B)
#   /opt/sglang-loopus/port              this repo's port + apply script
#
# Env: WITH_GPTQ=1 also pulls palmfuture/Qwen4-35B-A3B-GPTQ-Int4 (no-loop ceiling only)
set -u
export HF_ENDPOINT=https://hf-mirror.com
M=/opt/models/qwen4-sgl
L=/opt/sglang-loopus
LOG=/data/logs/rebuild.log
ADAPT_SHA=a98f17379630b4d0213ee5b5242c420865bd5558f157dc0a94473d1cc8017d12
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$M" "$L" /data/logs /opt/tmp
say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
mon(){ echo "mon anon=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat) file=$(awk '/^file /{print $2}' /sys/fs/cgroup/memory.stat) oom_kill=$(awk '/^oom_kill /{print $2}' /sys/fs/cgroup/memory.events)" | tee -a "$LOG"; }

say "=== preflight ==="; mon
df -hT /opt /data | tail -2
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
[ "$(awk '/^oom_kill /{print $2}' /sys/fs/cgroup/memory.events)" = "0" ] || { say "ABORT: oom_kill already non-zero"; exit 9; }

say "=== venv ==="
if [ ! -x /opt/sglang-venv/bin/python ]; then
  /opt/conda/bin/python -m venv /opt/sglang-venv || exit 11
fi
P=/opt/sglang-venv/bin/pip
$P install -q -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple
say "=== pip sglang 1.0.0 + multimodal deps (binary wheels only) ==="; mon
$P install --only-binary=:all: -i https://pypi.tuna.tsinghua.edu.cn/simple \
   sglang==1.0.0 decord av imageio-ffmpeg 2>&1 | tail -4
/opt/sglang-venv/bin/python - <<'PY' || exit 13
import sglang, torch, decord, av, torchvision, imageio_ffmpeg  # noqa
print("SGLANG_OK", sglang.__version__, "torch", torch.__version__,
      "cc", torch.cuda.get_device_capability())
PY

say "=== install LoopUS port into the venv package ==="; mon
SPKG=$(/opt/sglang-venv/bin/python -c "import sglang,os;print(os.path.dirname(sglang.__file__))")
mkdir -p "$L/port"
cp -f "$HERE/qwen4_loopus_port.py" "$HERE/apply_loopus_port.py" "$L/port/"
/opt/sglang-venv/bin/python "$L/port/apply_loopus_port.py" --sglang_dir "$SPKG" || exit 14

say "=== download LoopUS adapter (126MB) + verify sha256 ==="
mkdir -p "$L/adapter"
/opt/sglang-venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
p = hf_hub_download("yhfgyyf/loop-Qwen4-35B-A3B-FP8", "loopus_adapter.pt", local_dir="/opt/sglang-loopus/adapter")
print("ADAPTER_AT", p)
PY
echo "$ADAPT_SHA  $L/adapter/loopus_adapter.pt" | sha256sum -c - || { say "ABORT: adapter sha mismatch"; exit 15; }
mon

say "=== download Qwen4-35B-A3B-FP8 (60.2 GB) ==="; mon
/opt/sglang-venv/bin/python - <<'PY' || exit 16
import glob, os, time
from huggingface_hub import snapshot_download
dst = "/opt/models/qwen4-sgl/fp8"
t0 = time.time()
snapshot_download("Qwen/Qwen4-35B-A3B-FP8", local_dir=dst, max_workers=4,
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.py"])
for f in glob.glob(dst + "/**/*.safetensors", recursive=True):
    try:
        fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
    except OSError:
        pass
print("FP8_DL_OK %.1fs" % (time.time() - t0),
      "bytes", sum(os.path.getsize(f) for f in glob.glob(dst + "/*.safetensors")))
PY
mon

if [ "${WITH_GPTQ:-0}" = "1" ]; then
  say "=== download GPTQ-Int4 (62 GB, no-loop ceiling control only) ==="; mon
  /opt/sglang-venv/bin/python - <<'PY' || exit 17
from huggingface_hub import snapshot_download
snapshot_download("palmfuture/Qwen4-35B-A3B-GPTQ-Int4", local_dir="/opt/models/qwen4-sgl/gptq-int4",
                  max_workers=4, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.py"])
print("GPTQ_DL_OK")
PY
  mon
fi

say "=== sanity: port importable + adapter readable ==="
SGLANG_QWEN4_LOOPUS_CKPT="$L/adapter/loopus_adapter.pt" /opt/sglang-venv/bin/python - <<'PY' || exit 18
from sglang.srt.models import qwen4_loopus_port as port
print("PORT_IMPORT_OK", port.ckpt_path())
import torch
ck = torch.load(port.ckpt_path(), map_location="cpu", weights_only=True)
print("ADAPTER", ck["config"])
PY
say "=== DONE ==="; mon
