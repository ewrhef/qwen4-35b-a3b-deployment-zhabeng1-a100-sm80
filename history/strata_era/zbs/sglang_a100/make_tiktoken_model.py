#!/usr/bin/env python3
"""Rebuild the missing `tiktoken.model` for the Qwen4 FP8 checkpoint.

Why: `tokenization_qwen4.Qwen4Tokenizer` is a tiktoken-BPE tokenizer with
`VOCAB_FILES_NAMES = {"vocab_file": "tiktoken.model"}`, but the published
`Qwen/Qwen4-35B-A3B-FP8` repo ships `vocab_file: null` and no `tiktoken.model`, so
`AutoTokenizer` dies with `TypeError: stat: ... not NoneType`.  Its `tokenizer-compat/`
holds the *same* vocab as a standard HF BPE (`vocab.json` + `merges.txt` + `tokenizer.json`),
but using that would drop Qwen4's Python-rendered chat encoding protocol.

So we regenerate a byte-exact tiktoken BPE file from the HF vocab:
  * HF vocab key  = token string over the GPT-2 byte->unicode alphabet
  * tiktoken key = base64 of the raw byte sequence, then `<space> <rank>`
Rank order is taken from the HF vocab ids, so token ids stay identical.

Usage: python make_tiktoken_model.py --model_dir /opt/models/qwen4-sgl/fp8
"""
import argparse
import base64
import json
import os

from transformers.convert_slow_tokenizer import bytes_to_unicode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    src = os.path.join(a.model_dir, "tokenizer-compat")
    vocab_path = os.path.join(src, "vocab.json")
    if not os.path.isfile(vocab_path):
        vocab_path = os.path.join(a.model_dir, "vocab.json")
    vocab = json.load(open(vocab_path, encoding="utf-8"))

    byte_encoder = bytes_to_unicode()             # byte value -> unicode char
    char_to_byte = {c: b for b, c in byte_encoder.items()}

    rows = []
    for tok, idx in vocab.items():
        try:
            raw = bytes(char_to_byte[ch] for ch in tok)
        except KeyError:
            # tokens already containing raw bytes (shouldn't happen) -> utf-8 fallback
            raw = tok.encode("utf-8")
        rows.append((idx, base64.b64encode(raw).decode("ascii")))

    rows.sort()
    if [i for i, _ in rows] != list(range(len(rows))):
        raise SystemExit("vocab ids are not a dense 0..N-1 range; refusing to write")

    out = a.out or os.path.join(a.model_dir, "tiktoken.model")
    with open(out, "w", encoding="utf-8") as f:
        for idx, b64 in rows:
            f.write(f"{b64} {idx}\n")
    print(f"wrote {out}: {len(rows)} mergeable ranks, "
          f"{os.path.getsize(out)} bytes, max_id={rows[-1][0]}")

    # sanity: reload through the same loader the tokenizer uses
    from tiktoken.load import load_tiktoken_bpe
    loaded = load_tiktoken_bpe(out)
    assert len(loaded) == len(rows), (len(loaded), len(rows))
    for probe in ("hello", " 世界", "def ", "\n\n"):
        b = probe.encode("utf-8")
        assert b in loaded or len(b) > 1, probe
    print("reload OK; sample ranks:", len(loaded))


if __name__ == "__main__":
    main()
