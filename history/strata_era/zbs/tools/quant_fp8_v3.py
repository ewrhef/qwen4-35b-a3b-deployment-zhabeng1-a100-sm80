#!/usr/bin/env python3
"""Whittle-45B BF16 -> FP8 量化器 v3（GPU 加速 + 官方布局）

关键点：
1. 在 CUDA 上做 128x128 分块量化（向量化，快）
2. 打包专家 mlp.experts.gate_up_proj [E,2I,H] / down_proj [E,H,I] 拆成逐专家权重
3. ngram 表 model.ngram_embedding.shard_N.weight -> fp8 + 单个 weight_scale
4. 其余（embed/lm_head/norm/A_log/dt_bias/conv1d/router/shared_expert/hyper）保持 BF16
5. 全程峰值内存 < 4GB（逐张量进出）
用法: python3 quant_fp8_v3.py <src> <dst>
"""
import json, os, sys, math, struct, shutil
import numpy as np
import torch

BLOCK = 128
FP8_MAX = 448.0
MAX_SHARD = 4 * 10**9

KEEP_PATTERNS = ('embed_tokens', 'lm_head', 'norm', 'A_log', 'dt_bias', 'conv1d',
                 'hyper_connection', 'layer_multipliers', 'heads_offsets', 'vocab_sizes',
                 'mlp.gate.weight', 'ple.key_proj', 'ple.value_proj', 'ple_norm',
                 '.gate.weight', 'shared_expert')


def read_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(n).decode()), 8 + n


NP_DT = {'BF16': np.uint16, 'F16': np.float16, 'F32': np.float32,
         'I8': np.int8, 'U8': np.uint8, 'F8_E4M3': np.uint8}


def load_tensor(path, name, hdr, off):
    info = hdr[name]
    dt, shape = info['dtype'], info['shape']
    s, e = info['data_offsets']
    arr = np.memmap(path, dtype=NP_DT[dt], mode='r', offset=off + s, shape=(e - s,))
    if dt == 'BF16':
        t = torch.from_numpy(np.array(arr)).view(torch.bfloat16).reshape(shape).float()
    elif dt == 'F16':
        t = torch.from_numpy(np.array(arr)).view(torch.float16).reshape(shape).float()
    elif dt == 'F32':
        t = torch.from_numpy(np.array(arr)).view(torch.float32).reshape(shape)
    elif dt == 'F8_E4M3':
        t = torch.from_numpy(np.array(arr)).view(torch.float8_e4m3fn).reshape(shape)
    else:
        t = torch.from_numpy(np.array(arr)).reshape(shape)
    del arr
    return t, dt, shape


def quant2d(t):  # t: [r,c] float32 cuda -> (fp8 cpu, scale_inv cpu)
    r, c = t.shape
    nr, nc = math.ceil(r / BLOCK), math.ceil(c / BLOCK)
    pad_r, pad_c = nr * BLOCK - r, nc * BLOCK - c
    x = torch.nn.functional.pad(t, (0, pad_c, 0, pad_r)) if (pad_r or pad_c) else t
    xb = x.reshape(nr, BLOCK, nc, BLOCK)
    amax = xb.abs().amax(dim=(1, 3)).clamp_min(1e-8)
    scale = amax / FP8_MAX
    q = (xb / scale[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX)
    q = q.reshape(nr * BLOCK, nc * BLOCK).to(torch.float8_e4m3fn)[:r, :c]
    return q.cpu(), scale.cpu()


class Writer:
    def __init__(self, dst):
        self.dst = dst; self.idx = 0; self.off = 0; self.hdr = {}; self.map = {}
        os.makedirs(dst, exist_ok=True); self._new()

    def _new(self):
        self.idx += 1; self.off = 0; self.hdr = {}
        self.path = os.path.join(self.dst, f'model-{self.idx:05d}.safetensors')

    def add(self, name, tensor, dtype_name):
        raw = tensor.contiguous().view(torch.uint8).numpy().tobytes() if dtype_name == 'F8_E4M3' \
            else tensor.contiguous().numpy().tobytes()
        if self.off + len(raw) > MAX_SHARD and self.hdr:
            self.close(); self._new()
        self.hdr[name] = {'dtype': dtype_name, 'shape': list(tensor.shape),
                          'data_offsets': [self.off, self.off + len(raw)]}
        with open(self.path, 'ab') as f:
            f.write(raw)
        self.off += len(raw)
        self.map[name] = os.path.basename(self.path)

    def close(self):
        if not self.hdr:
            return
        hb = json.dumps(self.hdr, separators=(',', ':')).encode()
        with open(self.path, 'r+b') as fp:
            fp.seek(0); fp.write(struct.pack('<Q', len(hb))); fp.seek(0, 2); fp.write(hb)


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    # 预创建每个分片的 8 字节头占位
    idx = json.load(open(os.path.join(src, 'model.safetensors.index.json')))
    files = sorted(set(idx['weight_map'].values()))
    w = Writer(dst)
    open(w.path, 'wb').write(b'\x00' * 8)
    ngram_scale = None
    stats = dict(q=0, keep=0, expert=0, ngram=0)

    for fi in files:
        path = os.path.join(src, fi)
        hdr, off = read_header(path)
        for name, info in hdr.items():
            t, dt, shape = load_tensor(path, name, hdr, off)
            low = name.lower()

            if 'ngram_embedding.shard' in low:
                g = t.cuda() if torch.cuda.is_available() else t
                amax = float(g.abs().max()); sc = amax / FP8_MAX if amax else 1.0
                q = (g / sc).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                w.add(name, q.cpu(), 'F8_E4M3'); stats['ngram'] += 1
                if ngram_scale is None:
                    ngram_scale = sc
                del g, q

            elif name.endswith('mlp.experts.gate_up_proj') or name.endswith('mlp.experts.down_proj'):
                base = name.rsplit('.mlp.experts.', 1)[0]
                g = t.cuda()
                E = g.shape[0]
                for e in range(E):
                    sl = g[e]
                    if name.endswith('gate_up_proj'):
                        I = sl.shape[0] // 2
                        for nm, part in (('gate_proj', sl[:I]), ('up_proj', sl[I:])):
                            q, sc = quant2d(part.contiguous())
                            w.add(f'{base}.mlp.experts.{e}.{nm}.weight', q, 'F8_E4M3')
                            w.add(f'{base}.mlp.experts.{e}.{nm}.weight_scale_inv', sc.float(), 'F32')
                    else:
                        q, sc = quant2d(sl.contiguous())
                        w.add(f'{base}.mlp.experts.{e}.down_proj.weight', q, 'F8_E4M3')
                        w.add(f'{base}.mlp.experts.{e}.down_proj.weight_scale_inv', sc.float(), 'F32')
                stats['expert'] += 1
                del g

            elif name.endswith('.weight') and len(shape) == 2 and not any(k in low for k in KEEP_PATTERNS):
                g = t.cuda()
                q, sc = quant2d(g)
                w.add(name, q, 'F8_E4M3')
                w.add(name + '_scale_inv', sc.float(), 'F32')
                stats['q'] += 1
                del g, q, sc

            else:
                w.add(name, t, 'F32' if dt == 'F32' else ('F16' if dt == 'F16' else 'BF16'))
                stats['keep'] += 1

            del t
        print(f'[{fi}] {stats}', flush=True)

    if ngram_scale is not None:
        w.add('model.ngram_embedding.weight_scale', torch.tensor([ngram_scale], dtype=torch.float32), 'F32')
    w.close()

    json.dump({'metadata': {}, 'weight_map': w.map},
              open(os.path.join(dst, 'model.safetensors.index.json'), 'w'))
    cfg = json.load(open(os.path.join(src, 'config.json')))
    cfg['quantization_config'] = {
        'quant_method': 'fp8', 'activation_scheme': 'dynamic',
        'weight_per_tensor': False, 'act_per_tensor': False,
        'weight_block_size': [BLOCK, BLOCK],
        'modules_to_not_convert': ['lm_head', 'model.embed_tokens'],
    }
    json.dump(cfg, open(os.path.join(dst, 'config.json'), 'w'), indent=2, ensure_ascii=False)
    for extra in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
                  'generation_config.json', 'vocab.json', 'merges.txt', 'preprocessor_config.json'):
        s = os.path.join(src, extra)
        if os.path.exists(s):
            shutil.copy(s, os.path.join(dst, extra))
    print('DONE', stats)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
