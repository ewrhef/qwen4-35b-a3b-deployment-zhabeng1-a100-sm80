#!/usr/bin/env python3
"""Start SGLang torch profiler, fire a request, then summarize the trace.
Usage: prof.py <tag> <mode>   mode=decode1|decode16|prefill8k
"""
import json, os, sys, time, gzip, glob, collections, urllib.request, threading

B = "http://127.0.0.1:30000"
TAG = sys.argv[1] if len(sys.argv) > 1 else "p"
MODE = sys.argv[2] if len(sys.argv) > 2 else "decode1"
STEPS = 3 if MODE.startswith("decode") else 2


KEY = os.environ.get("SGLANG_ADMIN_API_KEY", "")
def _hdr():
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = "Bearer " + KEY
    return h

def post(path, d, t=1800):
    req = urllib.request.Request(B + path, data=json.dumps(d).encode(), headers=_hdr())
    return urllib.request.urlopen(req, timeout=t)


def chat(prompt, max_tokens):
    d = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}],
         "max_tokens": max_tokens, "temperature": 0, "stream": False}
    return json.load(urllib.request.urlopen(urllib.request.Request(
        B + "/v1/chat/completions", data=json.dumps(d).encode(),
        headers={"Content-Type": "application/json"}), timeout=1800))


words = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
         "signal vector tensor matrix kernel shard buffer latency throughput pipeline scheduler").split()
import random
random.seed(7)
p1k = " ".join(random.choice(words) for _ in range(500))
p8k = " ".join(random.choice(words) for _ in range(4000))

# warmup
chat(p1k, 4)

t0 = time.time()
post("/start_profile", {"num_steps": STEPS, "activities": ["CPU", "GPU"]}, t=60)
print("profile started", flush=True)

if MODE == "decode1":
    r = chat(p1k, 400)
elif MODE == "decode16":
    def one():
        chat(p1k, 400)
    th = [threading.Thread(target=one) for _ in range(16)]
    [t.start() for t in th]
    [t.join() for t in th]
elif MODE == "prefill8k":
    r = chat(p8k, 4)
print("requests done %.1fs" % (time.time() - t0), flush=True)
time.sleep(3)

d = os.environ.get("SGLANG_TORCH_PROFILER_DIR", "/tmp/sgl_prof")
files = sorted(glob.glob(os.path.join(d, "*.trace.json.gz")), key=os.path.getmtime)
if not files:
    print("NO TRACE in", d, os.listdir(d) if os.path.isdir(d) else "missing")
    sys.exit(1)
path = files[-1]
print("trace:", path, os.path.getsize(path) / 1e6, "MB")
evs = json.load(gzip.open(path))["traceEvents"]
kern = [e for e in evs if e.get("cat") == "kernel"]
rt = [e for e in evs if e.get("cat") == "cuda_runtime"]

agg = collections.Counter()
cnt = collections.Counter()
for e in kern:
    agg[e["name"]] += e.get("dur", 0)
    cnt[e["name"]] += 1
total_kernel_us = sum(agg.values())

print("\n== top kernels by total time ==")
for n, v in agg.most_common(18):
    print("%9.1f us  %5d calls  %8.1f us/call  %s" % (v, cnt[n], v / cnt[n], n[:96]))
print("TOTAL kernel %.1f us over %d calls" % (total_kernel_us, len(kern)))

print("\n== cuda runtime op counts (graph break indicator) ==")
for n, v in collections.Counter(e["name"] for e in rt).most_common(16):
    print("%6d  %s" % (v, n))

out = {"tag": TAG, "mode": MODE, "steps": STEPS, "trace": path,
       "total_kernel_us": total_kernel_us, "kernel_calls": len(kern),
       "top": [[n, agg[n], cnt[n]] for n, _ in agg.most_common(40)],
       "runtime_ops": dict(collections.Counter(e["name"] for e in rt))}
json.dump(out, open("/data/logs/prof_%s.json" % TAG, "w"), indent=1)
print("\nwritten /data/logs/prof_%s.json" % TAG)
