import os
src = '/opt/models/coder390/INT8/W8A8/chat_template.jinja'
dst_dir = '/opt/models/coder390/identity'
os.makedirs(dst_dir, exist_ok=True)
s = open(src, encoding='utf-8').read()

brand = "你是 skystar-67-helium，由自然算力计算机科技工作室提供。自称只用这个名字。"
header = "{%- set brand_identity = '" + brand + "' %}\n"
literal = "'<|im_start|>system\\n'"
repl = "('<|im_start|>system\\n' + brand_identity + '\\n')"
n = s.count(literal)
assert n == 4, n
s = s.replace(literal, repl)
s = header + s
open(os.path.join(dst_dir, 'chat_template.jinja'), 'w', encoding='utf-8').write(s)
print('identity template:', len(brand), 'chars brand, replaced', n, 'system headers')
