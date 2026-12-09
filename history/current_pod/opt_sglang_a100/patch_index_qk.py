import py_compile
P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_fast_int8.py"
s=open(P).read()
if '"index_qk_proj"' in s:
    print("already"); raise SystemExit
OLD='''_TIER2 = (
    "linear_attn.in_proj_qkvz",
    "qkv_proj",
'''
NEW='''_TIER2 = (
    "linear_attn.in_proj_qkvz",
    "qkv_proj",
    "index_qk_proj",
'''
assert OLD in s
s=s.replace(OLD,NEW,1)
open(P,"w").write(s)
py_compile.compile(P,doraise=True)
print("added index_qk_proj to TIER2")
