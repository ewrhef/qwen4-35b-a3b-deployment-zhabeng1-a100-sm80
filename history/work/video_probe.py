import base64, json, urllib.request, urllib.error

B = "http://127.0.0.1:30000"
mp4 = "/tmp/mm/colors.mp4"
b = base64.b64encode(open(mp4, "rb").read()).decode()

payload = {"model": "qwen4", "temperature": 0, "max_tokens": 128,
           "messages": [{"role": "user", "content": [
               {"type": "text", "text": "这段视频的背景颜色先后出现了哪三种颜色？白色方块在做什么运动？"},
               {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + b}}]}]}
req = urllib.request.Request(B + "/v1/chat/completions", data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode())
    m = d["choices"][0]["message"]
    print("OK usage:", d.get("usage"))
    print("CONTENT:", (m.get("content") or "")[:400])
    print("REASON:", (m.get("reasoning_content") or "")[:150])
except urllib.error.HTTPError as e:
    print("HTTP", e.code)
    print(e.read().decode()[:800])
