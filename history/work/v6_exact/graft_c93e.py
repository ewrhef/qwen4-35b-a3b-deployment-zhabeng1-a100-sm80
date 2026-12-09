import json, os, struct, sys, shutil
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

D="/tmp/qwen4_c93e"
LOCAL="/opt/models/qwen4-int8-loop2/model-w8a8-00009.safetensors"
NEW="/opt/models/qwen4-int8-loop2/model-w8a8-00009-c93e.safetensors"
m=json.load(open(D+"/manifest.json"))
keymap={}
# shard31 is complete
p31=D+"/model-00031-of-00033.safetensors"
with safe_open(p31,framework="pt",device="cpu") as f:
    for k in m[p31]["keys"]:
        keymap[k]=f.get_tensor(k)
# shard32/33 only range data
p32=D+"/model-00032-of-00033.safetensors"; raw32=open(D+"/data32ms.bin","rb").read()
p33=D+"/head33.bin"; raw33=open(D+"/data33ms.bin","rb").read()
def load_range(meta, raw, range_start, name):
    base=meta["base"]
    for k in meta["keys"]:
        e=meta["header"][k]; a,b=e["data_offsets"]; start=base+a; end=base+b
        buf=raw[start-range_start:end-range_start]
        if len(buf)!=b-a: raise RuntimeError("range short %s %d != %d"%(k,len(buf),b-a))
        dt=e["dtype"]; shp=tuple(e["shape"])
        if dt=="BF16":
            t=torch.from_numpy(np.frombuffer(buf,dtype=np.uint16).copy()).view(torch.bfloat16).reshape(shp)
        elif dt=="F32":
            t=torch.from_numpy(np.frombuffer(buf,dtype=np.float32).copy()).reshape(shp)
        elif dt=="F16":
            t=torch.from_numpy(np.frombuffer(buf,dtype=np.float16).copy()).reshape(shp)
        elif dt=="I8": t=torch.from_numpy(np.frombuffer(buf,dtype=np.int8).copy()).reshape(shp)
        elif dt=="U8": t=torch.from_numpy(np.frombuffer(buf,dtype=np.uint8).copy()).reshape(shp)
        else: raise RuntimeError("dtype unsupported "+dt)
        keymap[k]=t
load_range(m[p32], raw32, 3926289080, "32")
load_range(m[p33], raw33, 1748477912, "33")
mtp_keys=set(k for k in keymap if k.startswith("mtp."))
print("official mtp",len(mtp_keys),flush=True)
with safe_open(LOCAL,framework="pt",device="cpu") as f:
    local_keys=list(f.keys())
    local_mtp=set(k for k in local_keys if k.startswith("mtp."))
    print("local mtp",len(local_mtp),"total",len(local_keys),flush=True)
    if mtp_keys != local_mtp: raise RuntimeError("mtp key set mismatch %s %s"%(len(mtp_keys),len(local_mtp)))
    for k in sorted(mtp_keys):
        t=f.get_tensor(k); o=keymap[k]
        if tuple(t.shape)!=tuple(o.shape): raise RuntimeError("shape mismatch %s %s %s"%(k,t.shape,o.shape))
        if t.dtype!=o.dtype: print("dtype differ",k,t.dtype,o.dtype,flush=True)
    data={k:f.get_tensor(k) for k in local_keys}
data.update({k:keymap[k] for k in mtp_keys})
print("saving",NEW,flush=True)
save_file(data,NEW)
print("SAVED",os.path.getsize(NEW),flush=True)
with safe_open(NEW,framework="pt",device="cpu") as f:
    n=len([k for k in f.keys() if k.startswith("mtp.")])
    print("VERIFY mtp",n,"total",len(f.keys()),flush=True)
