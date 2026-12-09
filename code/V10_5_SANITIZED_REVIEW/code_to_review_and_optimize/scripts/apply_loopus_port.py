#!/usr/bin/env python3
"""Install the LoopUS recurrent-depth port into an installed sglang tree.

Idempotent.  Three edits, all reversible:

  1. copy qwen4_loopus_port.py      -> <sglang>/srt/models/qwen4_loopus_port.py
  2. append a guarded import+hook    -> <sglang>/srt/models/qwen4_exp.py
  3. add the Qwen4 `</think>` branch -> <sglang>/srt/entrypoints/openai/serving_chat.py
     (only when `</think>` is a special token; otherwise the qwen3 reasoning parser
      loses the marker during detokenization)

Usage:
  python apply_loopus_port.py --sglang_dir /opt/sglang-venv/lib/python3.11/site-packages/sglang
  python apply_loopus_port.py --sglang_dir <...> --revert
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PORT_SRC = os.path.join(HERE, "qwen4_loopus_port.py")

HOOK_MARK = "# >>> qwen4_loopus_port hook >>>"
HOOK_END = "# <<< qwen4_loopus_port hook <<<"
HOOK = f"""{HOOK_MARK}
try:
    import os as _loopus_os
    if _loopus_os.environ.get("SGLANG_QWEN4_LOOPUS_CKPT", "").strip():
        from .qwen4_loopus_port import install_loader_hook as _loopus_install_hook
        _loopus_install_hook()
except Exception as _loopus_exc:  # never break a plain load
    import logging as _loopus_logging
    _loopus_logging.getLogger(__name__).exception("[LoopUS] hook failed: %s", _loopus_exc)
{HOOK_END}
"""

SC_MARK = "# qwen4_loopus: keep </think> for the qwen3 reasoning parser"
SC_ANCHOR = '        if self.reasoning_parser == "xing4_0":\n            request.skip_special_tokens = False\n'
SC_ADD = (
    SC_ANCHOR
    + f"        {SC_MARK}\n"
    + '        if (\n'
    + '            self.reasoning_parser in ("qwen3", "qwen3-thinking")\n'
    + '            and "</think>" in getattr(self.tokenizer_manager.tokenizer, "all_special_tokens", ())\n'
    + "        ):\n"
    + "            request.skip_special_tokens = False\n"
)


def patch_qwen4(models_dir: str, revert: bool) -> None:
    path = os.path.join(models_dir, "qwen4_exp.py")
    src = open(path, encoding="utf-8").read()
    if revert:
        if HOOK_MARK in src:
            head, _, rest = src.partition(HOOK_MARK)
            _, _, tail = rest.partition(HOOK_END)
            open(path, "w", encoding="utf-8").write(head + tail.lstrip("\n"))
            print(f"reverted hook in {path}")
        return
    if HOOK_MARK in src:
        print(f"hook already present in {path}")
        return
    if not src.endswith("\n"):
        src += "\n"
    open(path, "w", encoding="utf-8").write(src + "\n" + HOOK)
    print(f"appended hook to {path}")


def patch_serving_chat(path: str, revert: bool) -> None:
    if not os.path.isfile(path):
        print(f"WARNING: {path} missing; </think> patch skipped")
        return
    src = open(path, encoding="utf-8").read()
    if revert:
        if SC_MARK in src:
            open(path, "w", encoding="utf-8").write(src.replace(SC_ADD, SC_ANCHOR, 1))
            print(f"reverted </think> patch in {path}")
        return
    if SC_MARK in src:
        print(f"</think> patch already present in {path}")
        return
    if 'if self.reasoning_parser == "xing4_0":' not in src:
        print("WARNING: serving_chat anchor not found; patch by hand if the qwen3 parser drops </think>")
        return
    open(path, "w", encoding="utf-8").write(src.replace(SC_ANCHOR, SC_ADD, 1))
    print(f"patched </think> preservation in {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang_dir", required=True,
                    help="path to the installed `sglang` package (contains srt/)")
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    models = os.path.join(args.sglang_dir, "srt", "models")
    sc = os.path.join(args.sglang_dir, "srt", "entrypoints", "openai", "serving_chat.py")
    if not os.path.isfile(os.path.join(models, "qwen4_exp.py")):
        print(f"ERROR: {models}/qwen4_exp.py not found; wrong --sglang_dir?")
        return 1

    dst = os.path.join(models, "qwen4_loopus_port.py")
    if args.revert:
        patch_qwen4(models, True)
        patch_serving_chat(sc, True)
        if os.path.isfile(dst):
            os.rename(dst, dst + ".reverted")
        print("revert done")
        return 0

    if os.path.isfile(PORT_SRC):
        shutil.copy2(PORT_SRC, dst)
        print(f"installed {dst}")
    elif os.path.isfile(dst):
        print(f"using already-installed {dst}")
    else:
        print(f"ERROR: {PORT_SRC} missing and {dst} not installed")
        return 1
    patch_qwen4(models, False)
    patch_serving_chat(sc, False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
