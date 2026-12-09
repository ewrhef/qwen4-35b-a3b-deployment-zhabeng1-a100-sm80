#!/usr/bin/env python3
"""Conservative KV-page budget check for Qwen4 1M Prefill + MTP.

The scheduler allocates pages, not loose tokens.  An input that fills every
page by itself leaves no page for the MTP draft slots / generated token.
This is the condition that caused the 1,048,560 CPU-spin deadlock.
"""
import argparse
import math


def pages(n: int, page: int) -> int:
    return (n + page - 1) // page


def check(max_total: int, page: int, draft: int, gen: int, n: int) -> tuple[int, int]:
    total_pages = max_total // page
    # Conservative: input pages and draft/gen pages are not assumed to share
    # the last partial page.
    need = pages(n, page) + pages(draft, page) + pages(gen, page)
    return need, total_pages


def max_safe_n(max_total: int, page: int, draft: int, gen: int) -> int:
    total_pages = max_total // page
    reserved = pages(draft, page) + pages(gen, page)
    input_pages = total_pages - reserved
    return max(0, input_pages * page)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--max-total", type=int, default=1048576)
    p.add_argument("--page", type=int, default=64)
    p.add_argument("--draft", type=int, default=4)
    p.add_argument("--gen", type=int, default=1)
    p.add_argument("--n", type=int, default=1048560)
    a = p.parse_args()

    need, total = check(a.max_total, a.page, a.draft, a.gen, a.n)
    safe = max_safe_n(a.max_total, a.page, a.draft, a.gen)
    print(f"max_total={a.max_total} page={a.page} draft={a.draft} gen={a.gen}")
    print(f"N={a.n} need_pages={need} total_pages={total} ok={need <= total}")
    print(f"max_safe_N={safe} (do not exceed; 1,000,000 is the recommended smoke value)")
    return 0 if need <= total else 1


if __name__ == "__main__":
    raise SystemExit(main())
