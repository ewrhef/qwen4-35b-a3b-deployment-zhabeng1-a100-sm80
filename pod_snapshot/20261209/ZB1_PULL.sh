#!/usr/bin/env bash
# ZB1_PULL.sh — 只读收集 Pod 上生产运行的 SGLang 源码/脚本/进程/环境，用于 ITER_01 精准打补丁
# 不重启、不写入任何生产路径，仅使用 /tmp 暂存。
set -u
TS=$(date +%Y%m%d_%H%M%S)
OUT=/tmp/ZB1_PULL_${TS}
mkdir -p "$OUT"

VENV=/opt/sglang-venv
SP=$VENV/lib/python3.11/site-packages
PKG=$SP/sglang
DIST=$SP/sglang-1.0.0.dist-info
WHEEL=$(ls -1 /tmp/zb1_ref/sglang-1.0.0-*.whl 2>/dev/null | head -1)
REF=$OUT/_ref_sglang_1.0.0

echo "[1/9] 参考轮子与解包"
{
  echo "wheel=$WHEEL"
  ls -lh "$WHEEL" 2>/dev/null
} > "$OUT/ref_wheel.txt"
mkdir -p "$REF"
if [ -n "$WHEEL" ] && [ -f "$WHEEL" ]; then
  unzip -q -o "$WHEEL" -d "$REF" 2>>"$OUT/ref_wheel.txt"
  echo "ref_extracted=yes" >> "$OUT/ref_wheel.txt"
else
  echo "ref_extracted=no (wheel missing)" >> "$OUT/ref_wheel.txt"
fi

echo "[2/9] 逐文件 sha256 比对（安装树 vs 原版 1.0.0）"
"$VENV/bin/python" - "$PKG" "$REF/sglang" "$OUT" <<'PY'
import os, sys, hashlib, shutil
inst, ref, out = sys.argv[1], sys.argv[2], sys.argv[3]
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()
def walk(root):
    d = {}
    for dp, dn, fn in os.walk(root):
        dn[:] = [x for x in dn if x != '__pycache__']
        for f in fn:
            if f.endswith('.pyc'):
                continue
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root)
            d[rel] = p
    return d
A = walk(inst)
B = walk(ref) if os.path.isdir(ref) else {}
rows = []
changed = []
for rel, p in sorted(A.items()):
    if rel not in B:
        rows.append(('NEW', rel, sha(p), '')); changed.append(rel)
    else:
        ha, hb = sha(p), sha(B[rel])
        if ha != hb:
            rows.append(('MODIFIED', rel, ha, hb)); changed.append(rel)
for rel in sorted(B):
    if rel not in A:
        rows.append(('MISSING', rel, '', sha(B[rel])))
with open(os.path.join(out, 'sglang_diff.tsv'), 'w') as f:
    f.write("status\trelpath\tinstalled_sha256\toriginal_sha256\n")
    for r in rows:
        f.write("\t".join(r) + "\n")
os.makedirs(os.path.join(out, 'sglang_changed'), exist_ok=True)
os.makedirs(os.path.join(out, 'sglang_original'), exist_ok=True)
for rel in changed:
    dp = os.path.join(out, 'sglang_changed', rel)
    os.makedirs(os.path.dirname(dp), exist_ok=True)
    shutil.copy2(A[rel], dp)
    if rel in B:
        op = os.path.join(out, 'sglang_original', rel)
        os.makedirs(os.path.dirname(op), exist_ok=True)
        shutil.copy2(B[rel], op)
with open(os.path.join(out, 'sglang_diff_summary.txt'), 'w') as f:
    mod = sum(1 for r in rows if r[0] == 'MODIFIED')
    new = sum(1 for r in rows if r[0] == 'NEW')
    mis = sum(1 for r in rows if r[0] == 'MISSING')
    f.write(f"installed_files={len(A)} original_files={len(B)}\nMODIFIED={mod} NEW={new} MISSING={mis}\n")
print(open(os.path.join(out, 'sglang_diff_summary.txt')).read())
PY

echo "[3/9] RECORD 清单 + 安装树 sha256 全量清单"
cp "$DIST/RECORD" "$OUT/sglang_1.0.0_RECORD.txt" 2>/dev/null
(cd "$PKG" && find . -path ./__pycache__ -prune -o -type f ! -name '*.pyc' -print0 | xargs -0 sha256sum -b) > "$OUT/sglang_installed_sha256.txt" 2>/dev/null

echo "[4/9] /opt/sglang_a100 全量（脚本/.so/.cu/configs/docs）"
rsync -a --exclude '__pycache__' /opt/sglang_a100/ "$OUT/sglang_a100/" 2>/dev/null || cp -a /opt/sglang_a100 "$OUT/sglang_a100"

echo "[5/9] 运行进程：cmdline / environ / cwd / status"
mkdir -p "$OUT/process"
PIDS=$(ps -eo pid,args | grep -E "sglang.launch_server|sglang::scheduler|sglang::detokenizer|sglang::tokenizer" | grep -v grep | awk '{print $1}')
for pid in $PIDS; do
  d="$OUT/process/$pid"; mkdir -p "$d"
  tr '\0' '\n' < /proc/$pid/cmdline > "$d/cmdline.txt" 2>/dev/null
  tr '\0' '\n' < /proc/$pid/environ > "$d/environ.txt" 2>/dev/null
  readlink -f /proc/$pid/cwd > "$d/cwd.txt" 2>/dev/null
  cat /proc/$pid/status > "$d/status.txt" 2>/dev/null
  readlink -f /proc/$pid/exe > "$d/exe.txt" 2>/dev/null
done
ps -eo pid,ppid,etime,args --sort=pid | grep -E "sglang|launch_server" | grep -v grep > "$OUT/process/process_table.txt"

echo "[6/9] server_info / health / model_info"
curl -sS -m 10 http://127.0.0.1:30000/get_server_info > "$OUT/server_info.json" 2>"$OUT/server_info.err"
curl -sS -m 10 http://127.0.0.1:30000/health > "$OUT/health.txt" 2>>"$OUT/server_info.err"
curl -sS -m 10 http://127.0.0.1:30000/get_model_info > "$OUT/model_info.json" 2>>"$OUT/server_info.err"

echo "[7/9] 最近启动日志"
mkdir -p "$OUT/logs"
LOGDIR=/data/logs
for f in $LOGDIR/sglang_v6c16_r800k_m80.log $LOGDIR/serve_v6c16_m80.out; do
  [ -f "$f" ] && tail -n 1500 "$f" > "$OUT/logs/$(basename "$f").tail"
done
ls -lt $LOGDIR/*.log 2>/dev/null | head -10 > "$OUT/logs/log_files.txt"

echo "[8/9] pip freeze / 版本 / GPU / 编译器"
"$VENV/bin/pip" freeze > "$OUT/pip_freeze.txt" 2>&1
{
  "$VENV/bin/python" -V
  "$VENV/bin/python" -c "import torch,sglang;print('torch',torch.__version__);print('sglang',sglang.__version__);print('cuda',torch.version.cuda)"
  nvcc --version 2>&1 | tail -2
} > "$OUT/versions.txt" 2>&1
nvidia-smi > "$OUT/nvidia_smi.txt" 2>&1
nvidia-smi -L > "$OUT/nvidia_smi_L.txt" 2>&1
nvidia-smi topo -m > "$OUT/nvidia_smi_topo.txt" 2>&1

echo "[9/9] 模型目录软链接结构"
{
  echo "=== ls -laR (depth 3) ==="
  find /opt/models/qwen4-int8-loop2 -maxdepth 3 \( -type d -o -type f -o -type l \) -printf '%M %10s %p -> %l\n' 2>/dev/null
  echo
  echo "=== symlink -> realpath ==="
  find /opt/models/qwen4-int8-loop2 -maxdepth 3 -type l -print0 2>/dev/null | while IFS= read -r -d '' l; do printf '%s -> %s\n' "$l" "$(readlink -f "$l")"; done
} > "$OUT/model_dir_symlinks.txt" 2>&1
mkdir -p "$OUT/model_config"
for f in config.json generation_config.json tokenizer_config.json chat_template.jinja preprocessor_config.json; do
  [ -f "/opt/models/qwen4-int8-loop2/$f" ] && cp "/opt/models/qwen4-int8-loop2/$f" "$OUT/model_config/" 2>/dev/null
done

cp "$0" "$OUT/ZB1_PULL.sh" 2>/dev/null
tar czf "/tmp/ZB1_PULL_${TS}.tar.gz" -C "$OUT" --exclude='./_ref_sglang_1.0.0' .
echo "PACKAGE=/tmp/ZB1_PULL_${TS}.tar.gz"
ls -lh "/tmp/ZB1_PULL_${TS}.tar.gz"
