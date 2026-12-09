#!/bin/bash
set -u
BIN=${LLAMA_BIN:-/opt/iq3s/prebuilt-b12144/llama/llama-b12144/llama-server}
[ -x "$BIN" ] || BIN=/opt/iq3s/bin/llama-server
export LD_LIBRARY_PATH="$(dirname "$BIN"):${LD_LIBRARY_PATH:-}"
M=/opt/models/qwen3.8-flash-iq3s-sc117/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf
MTPFILE=/opt/models/qwen3.8-flash-iq3s-sc117/mtp-Qwen3.8-Flash-Next-Q4_0.gguf
DFILE=${DFILE:-/opt/models/qwen3.8-flash-iq3s-sc117/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf}
SPEC=${SPEC:-mtp}
CTX=${CTX:-524288}
SLOTS=${SLOTS:-4}
DRAFT=${DRAFT:-4}
BATCH=${BATCH:-2048}
UBATCH=${UBATCH:-512}
MTP=${MTP:-1}
KVQ=${KVQ:-0}
UNIFIED=${UNIFIED:-1}
PMIN=${PMIN:-0}
MMPROJ=${MMPROJ:-1}
MMOFFLOAD=${MMOFFLOAD:-1}
MMARGS=""
[ "$MMPROJ" = "1" ] && MMARGS="--mmproj /opt/models/qwen3.8-flash-iq3s-sc117/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
[ "$MMPROJ" = "1" ] && [ "$MMOFFLOAD" = "0" ] && MMARGS="$MMARGS --no-mmproj-offload"
KVARGS=""
PMINARGS=""
[ "$PMIN" != "0" ] && PMINARGS="--spec-draft-p-min $PMIN"
UNIARGS=""
[ "$UNIFIED" = "1" ] && UNIARGS="--kv-unified"
[ "$KVQ" = "1" ] && KVARGS="-ctk q8_0 -ctv q8_0"
ROPE=""
if [ "$CTX" -gt 262144 ]; then
  ROPE="--rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144"
fi
if [ "$SPEC" = "dflash" ]; then
  MTPARGS="-md $DFILE --spec-type draft-dflash --spec-draft-n-max ${DRAFT_DFLASH:-7}"
elif [ "$MTP" = "1" ]; then
  MTPARGS="-md $MTPFILE --spec-type draft-mtp --spec-draft-n-max $DRAFT"
else
  MTPARGS=""
fi
exec "$BIN" -m "$M" $MTPARGS \
  -ngl 99 -c "$CTX" -np "$SLOTS" -b "$BATCH" -ub "$UBATCH" \
  -fa on --jinja -lm mmap -lzm on \
  -a qwen3.8-flash-iq3s --metrics --no-webui -cb -t 4 --host 127.0.0.1 --port 8000 $UNIARGS $KVARGS $PMINARGS $MMARGS $ROPE