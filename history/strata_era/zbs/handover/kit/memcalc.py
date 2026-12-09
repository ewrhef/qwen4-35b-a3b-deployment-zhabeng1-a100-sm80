#!/usr/bin/env python3
"""显存预算计算器：给定 GPU、mamba slot、draft token 数，算能不能放下 512K。"""
import argparse
GIB = 1 << 30

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=float, default=79.4, help="可用显存 GiB")
    ap.add_argument("--weights", type=float, default=29.0, help="模型权重 GiB")
    ap.add_argument("--draft", type=float, default=3.83, help="draft 权重 GiB")
    ap.add_argument("--slots", type=int, default=104)
    ap.add_argument("--draft-tokens", type=int, default=6)
    ap.add_argument("--memfrac", type=float, default=0.94)
    ap.add_argument("--ctx", type=int, default=524288)
    ap.add_argument("--kv-bpt", type=float, default=40960.0, help="每 token KV 字节（目标+draft，40KiB）")
    a = ap.parse_args()

    budget = a.gpu * a.memfrac
    per_slot_ssm = 0.0764          # GiB / slot（7.95 GiB @104）
    per_slot_conv = 0.0050
    per_slot_inter = 0.1137 * (a.draft_tokens / 6.0)   # 11.81 GiB @104/6
    mamba = a.slots * (per_slot_ssm + per_slot_conv + per_slot_inter)
    fixed = a.weights + a.draft + mamba
    kv = budget - fixed
    kv_tokens = kv * GIB / a.kv_bpt
    need = a.ctx * 1.03
    print(f"GPU {a.gpu:.1f} GiB  mem-fraction {a.memfrac}  => 预算 {budget:.1f} GiB")
    print(f"权重 {a.weights:.1f} + draft {a.draft:.2f} + mamba {mamba:.1f} = {fixed:.1f} GiB")
    print(f"留给 KV: {kv:.1f} GiB => {kv_tokens:,.0f} token（需要 {need:,.0f}）")
    print(f"并发上限: {a.slots // 5} 路")
    if kv_tokens < need:
        print("!! KV 不够装下目标上下文，减 slot 或降 memfrac 之外的占用")
    if kv < 3.0:
        print("!! KV 之后余量 < 3GiB，长预填会 OOM（256K 实测在 3GiB 余量下才稳）")

if __name__ == "__main__":
    main()
