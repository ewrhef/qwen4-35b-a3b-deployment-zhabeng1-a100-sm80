import json, sys

A = json.load(open("/data/logs/det_GDA.json"))["n4500"]
B = json.load(open("/data/logs/det_GDB.json"))["n4500"]
ra, rb = A["runs"][0], B["runs"][0]
ia, la, ib, lb = ra["ids"], ra["lps"], rb["ids"], rb["lps"]
n = min(len(ia), len(ib))
print("i A_id A_lp B_id B_lp")
for i in range(min(8, n)):
    print(i, ia[i], "%+.10f" % la[i], ib[i], "%+.10f" % lb[i])
eq = sum(1 for i in range(n) if ia[i] == ib[i])
fd = next((i for i in range(n) if ia[i] != ib[i]), None)
print("equal", eq, "/", n, "first_diff", fd, "max_dlogp %.6f" % max(abs(la[i] - lb[i]) for i in range(n)))
for tag, D in (("A", A), ("B", B)):
    for r in range(len(D["runs"])):
        print(tag, "run%d len=%d" % (r, len(D["runs"][r]["ids"])), "lps[:3]", ["%+.9f" % x for x in D["runs"][r]["lps"][:3]])
    if len(D["runs"]) > 1:
        m = min(len(D["runs"][0]["ids"]), len(D["runs"][1]["ids"]))
        print(tag, "r0vsr1 eq", sum(1 for i in range(m) if D["runs"][0]["ids"][i] == D["runs"][1]["ids"][i]), "/", m)
