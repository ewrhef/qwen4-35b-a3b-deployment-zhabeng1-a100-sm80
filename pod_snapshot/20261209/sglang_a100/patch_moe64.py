p='/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/quantization/w8a8_int8.py'
s=open(p).read()
s=s.replace('"xq": torch.empty((8, 2048), dtype=torch.int8, device=device),','"xq": torch.empty((64, 2048), dtype=torch.int8, device=device),')
s=s.replace('"h": torch.empty((64, 512), dtype=torch.bfloat16, device=device),','"h": torch.empty((512, 512), dtype=torch.bfloat16, device=device),')
s=s.replace('"hq": torch.empty((64, 512), dtype=torch.int8, device=device),','"hq": torch.empty((512, 512), dtype=torch.int8, device=device),')
s=s.replace('"out": torch.empty((8, 2048), dtype=torch.bfloat16, device=device),','"out": torch.empty((64, 2048), dtype=torch.bfloat16, device=device),')
s=s.replace('1 <= x.shape[0] <= 8\n            and _os.environ.get("MOE_DP4A_M1", "0") == "1"','1 <= x.shape[0] <= 64\n            and _os.environ.get("MOE_DP4A_M1", "0") == "1"')
open(p,'w').write(s)
print('MOE64_PATCH_OK', 'xq": torch.empty((64' in s, '<= 64' in s)
