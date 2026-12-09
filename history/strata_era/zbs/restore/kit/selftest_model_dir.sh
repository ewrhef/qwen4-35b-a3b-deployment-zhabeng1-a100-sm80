#!/bin/bash
# 自测：用假 base 目录验证 make_int4_fixed 产出的 model dir 结构正确。
# 不下载权重、不需要 GPU。
set -u
cd "$(dirname "$0")"
T=/tmp/selftest_model
rm -rf $T; mkdir -p $T/base
PATCH_SRC=/tmp/fixed/patch_bf16.safetensors
[ -f "$PATCH_SRC" ] || { echo "SKIP: $PATCH_SRC 不存在（先跑一次真构建）"; exit 0; }

# 假 base
head -c 1024 /dev/urandom > $T/base/model.safetensors
cat > $T/base/model.safetensors.index.json <<'J'
{
 "metadata": {"total_size": 1024},
 "weight_map": {
  "lm_head.weight": "model.safetensors",
  "model.language_model.layers.0.linear_attn.in_proj_a.weight_packed": "model.safetensors",
  "model.language_model.layers.0.linear_attn.in_proj_b.weight_packed": "model.safetensors"
 }
}
J
cat > $T/base/config.json <<'J'
{
 "architectures": ["Qwen3_5MoeForConditionalGeneration"],
 "max_position_embeddings": 262144,
 "text_config": {
   "max_position_embeddings": 262144,
   "rope_parameters": {"rope_type": "default", "rope_theta": 10000000},
   "quantization_config": {"quant_method": "compressed-tensors", "ignore": ["lm_head", "x.in_proj_a", "x.in_proj_b"]}
 }
}
J
cat > $T/bad.json <<'J'
[{"layer":"model.language_model.layers.0.linear_attn.in_proj_a","shard":"model-00001-of-00002.safetensors","off":[0,491520],"dtype":"BF16","shape":[48,5120]},
 {"layer":"model.language_model.layers.0.linear_attn.in_proj_b","shard":"model-00001-of-00002.safetensors","off":[491520,983040],"dtype":"BF16","shape":[48,5120]}]
J

python3 make_int4_fixed.py --base $T/base --out $T/out --bad-layers $T/bad.json --patch-from "$PATCH_SRC" --apply || exit 1

echo '--- assertions ---'
python3 - "$T" <<'PY'
import json, os, sys
T = sys.argv[1]
out = os.path.join(T, 'out')
fails = []
def chk(name, cond, detail=''):
    print(('  PASS  ' if cond else '  FAIL  ') + name + ('' if cond else '  ' + str(detail)))
    if not cond: fails.append(name)
shard = os.path.join(out, 'model.safetensors')
chk('shard is symlink and resolves', os.path.islink(shard) and os.path.exists(shard))
chk('patch present', os.path.exists(os.path.join(out, 'patch_bf16.safetensors')))
chk('patch size matches', os.path.getsize(os.path.join(out,'patch_bf16.safetensors')) == os.path.getsize(os.path.join('/tmp/fixed','patch_bf16.safetensors')))
idx = json.load(open(os.path.join(out, 'model.safetensors.index.json')))
wm = idx['weight_map']
chk('in_proj_ba added', any(k.endswith('in_proj_ba.weight') for k in wm))
chk('in_proj_a/b removed', not any(k.endswith('.in_proj_a.weight') or k.endswith('.in_proj_b.weight') for k in wm))
missing = [v for v in set(wm.values()) if not os.path.exists(os.path.join(out, v))]
chk('every index entry resolves', not missing, missing[:3])
cfg = json.load(open(os.path.join(out, 'config.json')))
tc = cfg.get('text_config', cfg)
chk('yarn applied', tc['rope_parameters'].get('rope_type') == 'yarn')
chk('factor 2.0', abs(tc['rope_parameters'].get('factor', 0) - 2.0) < 1e-9)
chk('ctx 524288', cfg.get('max_position_embeddings') == 524288 and tc.get('max_position_embeddings') == 524288)
ign = tc['quantization_config']['ignore']
chk('ignore has fused name', any(i.endswith('in_proj_ba') for i in ign))
chk('ignore dropped in_proj_a/b', not any(i.endswith('in_proj_a') or i.endswith('in_proj_b') for i in ign))
print()
print('RESULT:', 'MODEL_DIR_OK' if not fails else str(len(fails)) + ' FAIL')
sys.exit(1 if fails else 0)
PY
