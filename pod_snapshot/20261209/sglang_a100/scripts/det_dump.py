import json, sys, urllib.request, random

B = "http://127.0.0.1:30000"


def post(path, d, t=1800):
    r = urllib.request.Request(B + path, data=json.dumps(d).encode(),
                               headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=t))


random.seed(1234)
words = ("signal vector tensor matrix kernel shard buffer latency throughput pipeline scheduler "
         "gradient entropy cluster memory network compute storage dispatch handler convex lattice "
         "orbital").split()
out = {}
for n in (500, 1990):
    k = int(n * 0.9) + 5
    p = " ".join(random.choice(words) for _ in range(k))
    runs = []
    for _ in range(3):
        d = {"text": p,
             "sampling_params": {"max_new_tokens": 48, "temperature": 0, "skip_special_tokens": False},
             "return_logprob": True, "logprob_start_len": -1}
        meta = post("/generate", d)["meta_info"]
        rows = meta["output_token_logprobs"]
        runs.append({"ids": [x[1] for x in rows], "lps": [x[0] for x in rows]})
    out["n%d" % n] = {"prompt_tokens": meta.get("prompt_tokens"), "runs": runs}

json.dump(out, open(sys.argv[1], "w"))
print("written", sys.argv[1], {k: v["prompt_tokens"] for k, v in out.items()})
