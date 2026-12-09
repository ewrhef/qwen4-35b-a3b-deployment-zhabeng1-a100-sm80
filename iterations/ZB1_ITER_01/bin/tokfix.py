#!/usr/bin/env python3
"""T07（v1.2.1 重写）：把 slow tokenizer 换成等价的 fast tokenizer。

v1.1 的 bug（取证 T25/T07 日志）：tmp 目录里 tokenizer_config.json 仍带 auto_map=Qwen4Tokenizer，
用 trust_remote_code 加载回来的还是 slow 类，于是“fast vs slow 一致”其实是 slow 和 slow 比，installed=None。
v1.2.1 做法：
  1. 用模型目录里的 tiktoken.model + tokenizer_config 的 pretokenize_regex，经 transformers 的 TikTokenConverter
     直接构造 tokenizers.Tokenizer，按 added_tokens_decoder 的原 id 加入特殊 token；
  2. 与 slow 逐 token 比对：30 万字符语料（不加特殊 token）+ chat template 渲染文本（解析特殊 token）+ 两轮带
     工具调用/思考标签的对话；任一不一致就不装，并记录第一处差异；
  3. 一致才安装：写 tokenizer.json，把 tokenizer_config.json 软链换成副本（tokenizer_class=PreTrainedTokenizerFast，
     去掉 auto_map），原件备份到 /data/zb1/cache/tok_backup；
  4. 装后用 AutoTokenizer(trust_remote_code=True) 重新加载，必须 is_fast 且再比一遍一致，否则自动还原。
用法：tokfix.py            诊断+安装
      tokfix.py --revert   还原
"""
import glob, json, os, shutil, sys, time

M = "/opt/models/qwen4-int8-loop2"
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = "/data/zb1/results/ITER_01/tokenizer"; os.makedirs(O, exist_ok=True)
BK = "/data/zb1/cache/tok_backup"; os.makedirs(BK, exist_ok=True)
CFG, TJ = os.path.join(M, "tokenizer_config.json"), os.path.join(M, "tokenizer.json")


def revert():
    if os.path.exists(TJ) and not os.path.exists(os.path.join(BK, "tokenizer.json.orig_present")):
        os.remove(TJ)
    link = os.path.join(BK, "tokenizer_config.json.link")
    if os.path.exists(link):
        tgt = open(link).read().strip()
        if os.path.lexists(CFG): os.remove(CFG)
        os.symlink(tgt, CFG)
    print("[tokfix] reverted")


if "--revert" in sys.argv:
    revert(); sys.exit(0)

from transformers import AutoTokenizer, PreTrainedTokenizerFast  # noqa: E402

txt = open(os.path.join(PKG, "data", "corpus.txt"), encoding="utf-8").read()
sample = txt[:300000]
rep = {"files_before": sorted(os.path.basename(p) for p in glob.glob(M + "/*token*") + glob.glob(M + "/*vocab*"))}


def timeit(tk):
    s = txt[1000000:1110000]
    t = time.perf_counter(); n = len(tk(s, add_special_tokens=False)["input_ids"]); return (time.perf_counter() - t) * 1000, n


tk0 = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
rep["is_fast_before"] = bool(getattr(tk0, "is_fast", False)); rep["class_before"] = type(tk0).__name__
rep["tok30k_ms_before"], rep["tok30k_n"] = timeit(tk0)

msgs = [
    {"role": "system", "content": "你是助手。"},
    {"role": "user", "content": "测试 test 123，算一下 17×23，再调用工具查天气。"},
    {"role": "assistant", "content": "<think>先算再查</think>391。", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "北京"}}}]},
    {"role": "tool", "content": "{\"temp\": 3}"},
    {"role": "user", "content": "谢谢 😀 \t\n  多空格   end"},
]


def render(tk):
    try:
        return tk0.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception as e:
        return f"<<template error {e}>>"


def compare(tk1):
    out = {}
    a = tk0(sample, add_special_tokens=False)["input_ids"]; b = tk1(sample, add_special_tokens=False)["input_ids"]
    out["corpus_equal"] = a == b
    tpl = render(tk0)
    a2 = tk0(tpl, add_special_tokens=False)["input_ids"]; b2 = tk1(tpl, add_special_tokens=False)["input_ids"]
    out["template_ids_equal"] = a2 == b2
    out["decode_equal"] = tk1.decode(b2) == tk0.decode(a2)
    for name, x, y in (("corpus", a, b), ("template", a2, b2)):
        if x != y:
            k = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            out["first_diff"] = {"where": name, "index": k, "len_slow": len(x), "len_fast": len(y),
                                 "slow": x[max(0, k - 3):k + 5], "fast": y[max(0, k - 3):k + 5],
                                 "slow_text": tk0.decode(x[max(0, k - 3):k + 5]), "fast_text": tk1.decode(y[max(0, k - 3):k + 5])}
            break
    out["all_equal"] = out["corpus_equal"] and out["template_ids_equal"] and out["decode_equal"]
    return out


rep["installed"] = None
if rep["is_fast_before"]:
    rep["note"] = "already fast"
else:
    cfg = json.load(open(CFG, encoding="utf-8"))
    vocab = os.path.join(M, "tiktoken.model")
    try:
        from tokenizers import AddedToken
        from transformers.convert_slow_tokenizer import TikTokenConverter
        added = sorted(((int(i), v) for i, v in (cfg.get("added_tokens_decoder") or {}).items()), key=lambda x: x[0])
        conv = TikTokenConverter(vocab_file=vocab, pattern=cfg["pretokenize_regex"])
        tok = conv.converted()
        base_n = tok.get_vocab_size()
        rep["tiktoken_ranks"] = base_n
        bad = [(i, v["content"]) for i, v in added if i < base_n]
        if bad:
            raise RuntimeError(f"special token ids overlap ranks: {bad[:3]}")
        for i, v in added:  # 必须按原 id 连续追加，否则 id 会错位
            if tok.get_vocab_size() != i:
                raise RuntimeError(f"special token id gap: expect {tok.get_vocab_size()} got {i} ({v['content']})")
            tok.add_special_tokens([AddedToken(v["content"], special=bool(v.get("special", True)),
                                               normalized=bool(v.get("normalized", False)), lstrip=bool(v.get("lstrip", False)),
                                               rstrip=bool(v.get("rstrip", False)), single_word=bool(v.get("single_word", False)))])
        kw = {k: cfg[k] for k in ("eos_token", "pad_token", "unk_token", "bos_token") if cfg.get(k)}
        tk1 = PreTrainedTokenizerFast(tokenizer_object=tok, clean_up_tokenization_spaces=cfg.get("clean_up_tokenization_spaces", False), **kw)
        rep["build"] = "tiktoken_converter"
        rep.update({f"cmp_{k}": v for k, v in compare(tk1).items()})
        if rep["cmp_all_equal"]:
            open(os.path.join(BK, "tokenizer_config.json.link"), "w").write(os.readlink(CFG) if os.path.islink(CFG) else CFG)
            shutil.copy(os.path.realpath(CFG), os.path.join(BK, "tokenizer_config.json.orig"))
            if os.path.exists(TJ): open(os.path.join(BK, "tokenizer.json.orig_present"), "w").write("1")
            tok.save(TJ)
            new_cfg = {k: v for k, v in cfg.items() if k != "auto_map"}
            new_cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
            if os.path.lexists(CFG): os.remove(CFG)          # 只换模型目录里的软链，不改共享目标
            json.dump(new_cfg, open(CFG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            tk2 = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
            post = compare(tk2) if getattr(tk2, "is_fast", False) else {"all_equal": False, "reason": "reload not fast"}
            rep["post_install"] = post
            if post.get("all_equal"):
                rep["installed"] = TJ
                print("[ZB1-ACTIVE] tokfix fast tokenizer installed", flush=True)
            else:
                revert(); rep["installed"] = None; rep["reverted"] = True
    except Exception as e:
        rep["build_error"] = repr(e)[:400]

tk3 = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
rep["is_fast_after"] = bool(getattr(tk3, "is_fast", False)); rep["class_after"] = type(tk3).__name__
rep["tok30k_ms_after"], _ = timeit(tk3)
json.dump(rep, open(O + "/report.json", "w"), ensure_ascii=False, indent=1)
json.dump({k: rep[k] for k in ("is_fast_before", "is_fast_after", "tok30k_ms_before", "tok30k_ms_after")}, open(O + "/metrics.json", "w"))
print(json.dumps(rep, ensure_ascii=False, indent=1))
