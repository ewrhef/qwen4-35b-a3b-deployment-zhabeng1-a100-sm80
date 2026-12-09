import json, struct, urllib.request, sys

REPO="nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2"
BASE=f"https://hf-mirror.com/{REPO}/resolve/main"
INT4="/opt/models/coder390/INT4/W4A16"

def get(url, rng=None):
    req=urllib.request.Request(url, headers={"User-Agent":"curl/8"})
    if rng: req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
    return urllib.request.urlopen(req, timeout=120)

def read_header(shard):
    # safetensors: 8-byte little-endian header length, then JSON
    with get(f"{BASE}/{shard}", (0, 7)) as r:
        n=struct.unpack("<Q", r.read(8))[0]
    with get(f"{BASE}/{shard}", (8, 8+n-1)) as r:
        hdr=json.loads(r.read(n))
    hdr.pop("__metadata__", None)
    return n, hdr

# 1. INT4 里被量化的层
idx4=json.load(open(f"{INT4}/model.safetensors.index.json"))
packed={k[:-len(".weight_packed")] for k in idx4["weight_map"] if k.endswith(".weight_packed")}
print("INT4 量化层:", len(packed))

# 2. BF16 头部（只读元数据，不下权重）
idxb=json.load(open("/opt/models/coder390/BF16/model.safetensors.index.json"))
shards=sorted({v for v in idxb["weight_map"].values()})
print("BF16 分片:", shards)
shapes={}
for sh in shards:
    n,hdr=read_header(sh)
    print(f"  {sh}: header {n/1024:.0f} KB, {len(hdr)} tensors")
    for name,meta in hdr.items():
        shapes[name]=(sh, meta["data_offsets"], meta["dtype"], meta["shape"])

# 3. 找出 N % 64 != 0 的层
bad=[]
for layer in packed:
    key=layer+".weight"
    if key not in shapes: continue
    sh,off,dt,shape=shapes[key]
    if len(shape)>=1 and shape[0] % 64 != 0:
        bad.append((layer, sh, off, dt, shape))
bad.sort()
total=sum(o[1]+1-o[0] for _,_,o,_,_ in bad)
print(f"\n需要替换的层: {len(bad)} 个, 总字节 {total/1e6:.1f} MB")
for l,sh,off,dt,shape in bad[:12]:
    print(f"  {l}  {dt} {shape}")
json.dump([{"layer":l,"shard":sh,"off":o,"dtype":dt,"shape":s} for l,sh,o,dt,s in bad],
          open("/tmp/bad_layers.json","w"))
