import json, sys

A = json.load(open(sys.argv[1]))
B = json.load(open(sys.argv[2]))
ok = True
for key in sorted(A):
    a = A[key]["runs"][0]
    b = B[key]["runs"][0]
    same_ids = a["ids"] == b["ids"]
    n = min(len(a["lps"]), len(b["lps"]))
    maxd = max((abs(a["lps"][i] - b["lps"][i]) for i in range(n)), default=float("nan"))
    firstdiff = next((i for i in range(n) if a["lps"][i] != b["lps"][i]), None)
    print("%s ptok=%s ids_equal=%s max|dlogp|=%.9g first_diff=%s ntok=%d/%d"
          % (key, A[key]["prompt_tokens"], same_ids, maxd, firstdiff, len(a["ids"]), len(b["ids"])))
    if not same_ids or maxd != 0:
        ok = False
print("BITWISE_IDENTICAL:", ok)
