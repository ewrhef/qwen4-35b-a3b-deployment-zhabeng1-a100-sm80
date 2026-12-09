import json, sys


def load(p):
    return json.load(open(p))


A, B = load(sys.argv[1]), load(sys.argv[2])
allok = True
for k in sorted(A, key=lambda x: int(x[1:])):
    if k not in B:
        print("%s MISSING in B" % k)
        allok = False
        continue
    a, b = A[k], B[k]
    ia, la, ib, lb = a["ids"], a["lps"], b["ids"], b["lps"]
    n = min(len(ia), len(ib))
    eq = sum(1 for i in range(n) if ia[i] == ib[i])
    fd = next((i for i in range(n) if ia[i] != ib[i]), None)
    md = max((abs(la[i] - lb[i]) for i in range(n)), default=9.9)
    ok = (eq == n == len(ia) == len(ib)) and md == 0.0
    allok &= ok
    print("%-8s ptok=%s/%s equal=%d/%d first_diff=%s max|dlogp|=%.9g %s" % (
        k, a.get("prompt_tokens"), b.get("prompt_tokens"), eq, n, fd, md, "OK" if ok else "FAIL"))
print("ALL_BITWISE_IDENTICAL:", allok)
