#!/bin/bash
# 用法: apply.sh <dp4a|hc2|humming|qsatriton|mtprefill|zb12ring|tokmaphead|w4a8so|plefp8>
# 幂等：重复执行不会重复打补丁。补丁对 sglang 的改动只有两类：①新增 sglang/srt/zb1_ops.py ②在目标文件末尾追加带
# “>>> ZB1 <名>” 标记的块。全部改动均可由 bin/restore.sh 恢复（T01 快照）。GPU 自检前会先停掉 SGLang。
set -uo pipefail
Z=$(cd "$(dirname "$0")/.." && pwd); PY=/opt/sglang-venv/bin/python
SP=/opt/sglang-venv/lib/python3.11/site-packages/sglang
R=/data/zb1/results/ITER_01; mkdir -p $R/patches_applied $R/microbench $R/profile
WHAT=${1:?dp4a|hc2|humming|qsatriton|mtprefill|zb12ring|tokmaphead|w4a8so|plefp8}; OUT=$R/patches_applied/$WHAT.txt
exec > >(tee -a "$OUT") 2>&1
echo "===== apply $WHAT $(date '+%F %T')"
stop_server() {
  for p in $(pgrep -f 'python -m sglang[.]launch_server'); do kill -TERM "$p" 2>/dev/null; done; sleep 4
  for p in $(pgrep -f 'sglang::scheduler|sglang::detokenizer|sglang::subprocess'); do kill -9 "$p" 2>/dev/null; done
  for i in $(seq 1 30); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 2000 ] && break; sleep 2; done
}
build_ext() {
  [ -f /data/zb1/toolchain.env ] || { echo "[FAIL] 无 /data/zb1/toolchain.env（T03 未完成）"; exit 2; }
  source /data/zb1/toolchain.env
  MAX_JOBS=2 nice -n 10 $PY $Z/patches/build_ext.py || { echo "[FAIL] zb1_ops 编译失败"; exit 2; }
}
install_glue() {
  cp $Z/patches/zb1_ops.py $SP/srt/zb1_ops.py && echo "installed $SP/srt/zb1_ops.py sha=$(sha256sum $SP/srt/zb1_ops.py | cut -c1-16)"
}
append_block() {  # $1=file $2=tag $3=block-file
  if grep -q ">>> ZB1 $2" "$1"; then echo "block $2 already in $1"; return 0; fi
  cp "$1" "$1.bak.zb1_$2"
  { echo ""; echo "# >>> ZB1 $2"; cat "$3"; echo "# <<< ZB1 $2"; } >> "$1"
  $PY -m py_compile "$1" || { echo "[FAIL] $1 语法错误，已回退"; cp "$1.bak.zb1_$2" "$1"; exit 2; }
  echo "appended block $2 to $1"
}
MOE_BLOCK=$(mktemp); cat > $MOE_BLOCK <<'EOF'
try:
    from sglang.srt import zb1_ops as _zb1_ops
    _zb1_ops.patch_w8a8_moe(W8A8Int8MoEMethod)
except Exception as _zb1_e:
    print("[ZB1-DP4A] FALLBACK patch failed:", repr(_zb1_e), flush=True)
    raise
EOF
HC_BLOCK=$(mktemp); cat > $HC_BLOCK <<'EOF'
try:
    from sglang.srt.zb1_ops import wrap_fused_hc_mix as _zb1_wrap_hc
    fused_hc_mix = _zb1_wrap_hc(fused_hc_mix)
except Exception as _zb1_e:
    print("[ZB1-HC2] wrap failed:", repr(_zb1_e), flush=True)
    raise
EOF
find $SP -name __pycache__ -path '*zb1*' -prune -exec rm -rf {} + 2>/dev/null
case "$WHAT" in
  dp4a)
    build_ext; install_glue
    append_block $SP/srt/layers/quantization/w8a8_int8.py moe $MOE_BLOCK
    stop_server
    PYTHONPATH=$Z/patches $PY $Z/patches/selftest_dp4a.py ;;
  hc2)
    build_ext; install_glue
    append_block $SP/kernels/ops/gemm/hc_mix.py hc2 $HC_BLOCK
    stop_server
    PYTHONPATH=$Z/patches $PY $Z/patches/selftest_hc2.py ;;
  humming)
    $PY $Z/patches/zb12_patch.py humming || exit 2      # v1.2：0.1.20 前向要求 gemm_type
    install_glue
    append_block $SP/srt/layers/quantization/w8a8_int8.py moe $MOE_BLOCK
    stop_server
    $PY $Z/patches/selftest_humming.py ;;
  qsatriton)
    $PY - "$SP/srt/layers/attention/qwen_sparse_attn_backend.py" <<'EOF' || exit 2
import sys, shutil, py_compile
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
if "_ZB1_QSA_TRITON_DECODE" in s:
    print("qsatriton already applied"); sys.exit(0)
old = "        if is_hip():\n            relative_indices = torch.arange(\n"
n = s.count(old)
if n < 1 or "sparse_gqa_packed_decode_triton" not in s:
    print("[FAIL] 找不到 QSA ROCm Triton decode 分支，补丁不适用"); sys.exit(2)
shutil.copy(p, p + ".bak.zb1_qsatriton")
s = s.replace(old, "        if is_hip() or _ZB1_QSA_TRITON_DECODE:\n            relative_indices = torch.arange(\n")
s += ("\n# >>> ZB1 qsatriton\n_ZB1_QSA_TRITON_DECODE = os.environ.get('QWEN4_QSA_TRITON_DECODE', '0') == '1'\n"
      "if _ZB1_QSA_TRITON_DECODE:\n    print('[ZB1-ACTIVE] qsatriton', flush=True)\n# <<< ZB1 qsatriton\n")
open(p, "w", encoding="utf-8").write(s)
try:
    py_compile.compile(p, doraise=True)
except Exception as e:
    shutil.copy(p + ".bak.zb1_qsatriton", p); print("[FAIL] 语法错误已回退", e); sys.exit(2)
print(f"QSATRITON_APPLIED branches={n}")
EOF
    ;;
  zb12ring)
    # v1.2：修生产 bug —— backend 4 个调用点补传 ring_size（与 pool/metadata/indexer/graph 的 16 步长一致），并带 wide-draft 闸门
    stop_server
    $PY $Z/patches/zb12_patch.py ring && $PY $Z/patches/zb12_patch.py check && echo ZB12RING_APPLIED ;;
  tokmaphead)
    # v1.2：FR-Spec 词表裁剪时 INT8 lm_head 的行 scale 一起裁，草稿拿 BF16 hot-vocab head
    stop_server
    $PY $Z/patches/zb12_patch.py tokmaphead && echo TOKMAPHEAD_APPLIED ;;
  w4a8so)
    # v1.2：W4A8 依赖的 /opt/qwen4_sm80_ops_v5.so 在 Pod 重建后丢了，用包内原版 v5.cu（sha 5b5e49f7…）重编
    [ -f /data/zb1/toolchain.env ] || { echo "[FAIL] 无 /data/zb1/toolchain.env（T03 未完成）"; exit 2; }
    source /data/zb1/toolchain.env
    [ -f /opt/qwen4_sm80_ops_v5.so ] && cp /opt/qwen4_sm80_ops_v5.so /opt/qwen4_sm80_ops_v5.so.bak.zb12
    nice -n 10 nvcc -O3 --use_fast_math -arch=sm_80 -shared -Xcompiler -fPIC \
      -o /opt/qwen4_sm80_ops_v5.so $Z/patches/qwen4_sm80_ops_v5.cu -lcudart || { echo "[FAIL] v5.cu 编译失败"; exit 2; }
    $PY -c "import ctypes;l=ctypes.CDLL('/opt/qwen4_sm80_ops_v5.so');[getattr(l,s) for s in ('unpack_w4g64_to_i8row_forward','moe_w4a8_g64_smallm_forward','dense_dp4a_g64_fused_forward')];print('W4A8SO_OK')" || exit 2 ;;
  plefp8)
    # v1.2.1：PLE gather kernel 在 sm_80 用 uint8 位运算解码 fp8 e4m3（原代码用 sm_80 不支持的 fp8e4nv）
    stop_server
    $PY $Z/patches/zb12_patch.py plefp8 && echo PLEFP8_APPLIED ;;
  mtprefill)
    # 已确认 V6 的零拷贝 paged prefill（QWEN4_QSA_PAGED_PREFILL=1，默认开）就在生产代码里，本任务不打代码补丁：
    # 先剖析增量 prefill 的真实耗时构成（ZB2 据此写 kernel），再由 mtprefill 档做零拷贝开/关对照。
    bash $Z/bin/serve_zb1.sh prof && PROF_DIR=/data/zb1/prof $PY $Z/patches/mtprefill_profile.py --label before
    echo "MTPREFILL_PROFILE_DONE" ;;
  *) echo "unknown $WHAT"; exit 2 ;;
esac
RC=$?
rm -f $MOE_BLOCK $HC_BLOCK
echo "===== apply $WHAT rc=$RC"
exit $RC
