#!/usr/bin/env python3
"""Whittle-45B BF16 -> FP8 (block 128x128) 流式量化器

- 峰值内存 < 4GB（逐张量、分块处理，绝不同时加载整个模型）
- 输出 vLLM 兼容 FP8 checkpoint：
    * 线性/专家权重: <name>.weight (float8_e4m3fn) + <name>.weight_scale_inv (float32, 128x128 块)
    * ngram 表:       <name>.weight (fp8) + <name>.weight_scale (per-tensor 标量)
    * 其余（embed/lm_head/norm/A_log/dt_bias/conv1d/router 等）保持 BF16
用法: python3 quant_fp8.py <src_dir> <dst_dir>
"""
import json, os, sys, math, struct
import numpy as np

BLOCK = 128
FP8_MAX = 448.0

def read_safetensors_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n).decode('utf-8'))
    return hdr, 8 + n

def iter_tensor(path, name, hdr, data_off, dtype='bfloat16'):
    """内存映射方式逐块读取，返回 numpy 数组（可能很大，调用方需要分块处理）"""
    info = hdr[name]
    dt = info['dtype']
    shape = info['shape']
    s, e = info['data_offsets']
    np_dt = {'BF16': np.uint16, 'F16': np.float16, 'F32': np.float32, 'I8': np.int8, 'U8': np.uint8}[dt]
    mm = np.memmap(path, dtype=np_dt, mode='r', offset=data_off + s, shape=(e - s,))
    return mm, dt, shape

def bf16_to_f32(arr_u16):
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32)

def quant_block(x):          # x: float32 2D [r, c]
    amax = float(np.max(np.abs(x))) if x.size else 0.0
    scale = amax / FP8_MAX if amax > 0 else 1.0
    q = np.clip(x / scale, -FP8_MAX, FP8_MAX).astype(np.float8_e4m3fn) if hasattr(np, 'float8_e4m3fn') else None
    return q, scale

def split_packed_experts(name):
    """mlp.experts.gate_up_proj / mlp.experts.down_proj → [(new_name, which)]"""
    if name.endswith('.mlp.experts.gate_up_proj'):
        base = name[:-len('.gate_up_proj')]
        return base, 'gate_up'
    if name.endswith('.mlp.experts.down_proj'):
        base = name[:-len('.down_proj')]
        return base, 'down'
    return None, None


def should_quantize(name, shape):
    if name.endswith('.weight_scale') or name.endswith('.weight_scale_inv'):
        return False
    if not name.endswith('.weight'):
        return False
    if len(shape) != 2 and len(shape) != 3:
        return False
    keep = ('embed_tokens', 'lm_head', 'norm', 'A_log', 'dt_bias', 'conv1d',
            'hyper_connection', 'layer_multipliers', 'heads_offsets', 'vocab_sizes',
            'mlp.gate.weight', 'ple.key_proj', 'ple.value_proj')
    base = name.replace('model.', '')
    for k in keep:
        if k in base:
            return False
    return True

def is_ngram(name):
    return 'ngram_embedding.shard' in name or name.endswith('ngram_embedding.weight')

def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    idx_p = os.path.join(src, 'model.safetensors.index.json')
    idx = json.load(open(idx_p))
    wmap = idx['weight_map']
    files = sorted(set(wmap.values()))
    out_map = {}
    out_shard, out_idx, out_off = None, 0, 0
    MAX_SHARD = 5 * 10**9
    stats = {'q': 0, 'keep': 0, 'ngram': 0}

    def new_shard():
        nonlocal out_shard, out_idx, out_off
        out_idx += 1
        out_off = 0
        out_shard = os.path.join(dst, f'model-{out_idx:05d}.safetensors')
        with open(out_shard, 'wb') as f:
            f.write(struct.pack('<Q', 0))
        return out_shard

    def append(name, dtype, shape, raw_bytes):
        nonlocal out_off
        if out_shard is None: new_shard()
        hdr_path = out_shard + '.hdr'
        hdr = json.load(open(hdr_path)) if os.path.exists(hdr_path) else {}
        hdr[name] = {'dtype': dtype, 'shape': list(shape), 'data_offsets': [out_off, out_off + len(raw_bytes)]}
        with open(out_shard, 'ab') as f:
            f.write(raw_bytes)
        out_off += len(raw_bytes)
        json.dump(hdr, open(hdr_path, 'w'))
        out_map[name] = os.path.basename(out_shard)

    new_shard()
    for fi in files:
        path = os.path.join(src, fi)
        hdr, data_off = read_safetensors_header(path)
        for name, info in hdr.items():
            if name == '__metadata__': continue
            mm, dt, shape = iter_tensor(path, name, hdr, data_off)
            if is_ngram(name):
                x = bf16_to_f32(mm) if dt == 'BF16' else mm.astype(np.float32)
                amax = float(np.max(np.abs(x))) if x.size else 0.0
                scale = amax / FP8_MAX if amax > 0 else 1.0
                q = (x / scale).clip(-FP8_MAX, FP8_MAX).astype(np.float8_e4m3fn)
                append(name, 'F8_E4M3', shape, q.tobytes())
                stats['ngram'] += 1
                del x, q, mm
            elif should_quantize(name, shape):
                if len(shape) == 2:
                    r, c = shape
                    x = bf16_to_f32(mm) if dt == 'BF16' else mm.astype(np.float32)
                    x = x.reshape(r, c)
                    nr, nc = math.ceil(r / BLOCK), math.ceil(c / BLOCK)
                    qbuf = np.zeros((r, c), dtype=np.float8_e4m3fn)
                    scales = np.zeros((nr, nc), dtype=np.float32)
                    for i in range(nr):
                        for j in range(nc):
                            blk = x[i*BLOCK:(i+1)*BLOCK, j*BLOCK:(j+1)*BLOCK]
                            amax = float(np.max(np.abs(blk))) if blk.size else 0.0
                            sc = amax / FP8_MAX if amax > 0 else 1.0
                            scales[i, j] = sc
                            qbuf[i*BLOCK:(i+1)*BLOCK, j*BLOCK:(j+1)*BLOCK] = (blk / sc).clip(-FP8_MAX, FP8_MAX)
                    append(name, 'F8_E4M3', shape, qbuf.tobytes())
                    append(name + '_scale_inv', 'F32', scales.shape, scales.tobytes())
                    stats['q'] += 1
                    del x, qbuf, mm
                else:
                    append(name, dt, shape, np.asarray(mm).tobytes()); stats['keep'] += 1; del mm
            else:
                append(name, dt, shape, np.asarray(mm).tobytes()); stats['keep'] += 1; del mm
        # 每处理完一个源分片，打印进度
        print(f'[{fi}] q={stats["q"]} ngram={stats["ngram"]} keep={stats["keep"]}', flush=True)

    # 收尾：写头部 + 索引 + config 复制
    for f in os.listdir(dst):
        if f.endswith('.safetensors'):
            p = os.path.join(dst, f)
            hdr = json.load(open(p + '.hdr'))
            hdr_bytes = json.dumps(hdr, separators=(',', ':')).encode()
            with open(p, 'r+b') as fp:
                fp.write(struct.pack('<Q', len(hdr_bytes)))
                fp.seek(0, 2)
                fp.write(hdr_bytes)
            os.remove(p + '.hdr')
    json.dump({'metadata': {}, 'weight_map': out_map},
              open(os.path.join(dst, 'model.safetensors.index.json'), 'w'))
    cfg = json.load(open(os.path.join(src, 'config.json')))
    cfg['quantization_config'] = {
        'quant_method': 'fp8', 'activation_scheme': 'dynamic',
        'weight_per_tensor': False, 'act_per_tensor': False,
        'weight_block_size': [BLOCK, BLOCK],
        'modules_to_not_convert': ['lm_head', 'model.embed_tokens'],
    }
    json.dump(cfg, open(os.path.join(dst, 'config.json'), 'w'), indent=2, ensure_ascii=False)
    for extra in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'generation_config.json', 'vocab.json', 'merges.txt'):
        s = os.path.join(src, extra)
        if os.path.exists(s):
            import shutil; shutil.copy(s, os.path.join(dst, extra))
    print('DONE', stats)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
