import base64, json, os, time, urllib.request
from PIL import Image, ImageDraw, ImageFont

import av  # PyAV

B = "http://127.0.0.1:30000"
OUT = "/data/logs/multimodal_verified.json"
os.makedirs("/tmp/mm", exist_ok=True)

# ---- image: white bg, red top band, blue bottom band, big black text
img = Image.new("RGB", (640, 480), "white")
d = ImageDraw.Draw(img)
d.rectangle([0, 0, 640, 150], fill=(200, 30, 30))
d.rectangle([0, 330, 640, 480], fill=(30, 60, 200))
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 84)
except Exception:
    font = ImageFont.load_default()
d.text((30, 195), "A100-OK-739", fill=(0, 0, 0), font=font)
jpg = "/tmp/mm/a100_ok.jpg"
img.save(jpg, quality=95)

# ---- video: 2s @12fps, red -> green -> blue background, white square sliding right
mp4 = "/tmp/mm/colors.mp4"
frames = []
for i in range(24):
    c = [(220, 30, 30), (30, 160, 60), (30, 60, 220)][i // 8]
    f = Image.new("RGB", (320, 240), c)
    dd = ImageDraw.Draw(f)
    x = 20 + i * 9
    dd.rectangle([x, 90, x + 60, 150], fill="white")
    frames.append(f)

cont = av.open(mp4, mode="w")
st = cont.add_stream("libx264", rate=12)
st.width, st.height, st.pix_fmt = 320, 240, "yuv420p"
for f in frames:
    for pkt in st.encode(av.VideoFrame.from_image(f)):
        cont.mux(pkt)
for pkt in st.encode():
    cont.mux(pkt)
cont.close()


def b64(p):
    return base64.b64encode(open(p, "rb").read()).decode()


def chat(content, max_tokens=256):
    payload = {"model": "qwen4", "temperature": 0, "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(B + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read().decode())
    msg = d["choices"][0]["message"]
    return {"usage": d.get("usage", {}), "content": (msg.get("content") or ""),
            "reasoning": (msg.get("reasoning_content") or "")[:120], "latency": round(time.perf_counter() - t0, 2)}


res = {"image": {}, "video": {}, "text_ref": {}}
res["text_ref"] = chat([{"type": "text", "text": "你好，请用一句话介绍你自己。"}])
res["image"]["question"] = "图里的黑色大字写了什么？最上面横条和最下面横条分别是什么颜色？请简短回答。"
res["image"]["meta"] = {"bytes": os.path.getsize(jpg)}
res["image"]["resp"] = chat([
    {"type": "text", "text": res["image"]["question"]},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64(jpg)}}])
res["video"]["question"] = "这段视频的背景颜色先后出现了哪三种颜色？白色方块在做什么运动？请简短回答。"
res["video"]["meta"] = {"bytes": os.path.getsize(mp4), "frames": 24, "fps": 12}
res["video"]["resp"] = chat([
    {"type": "text", "text": res["video"]["question"]},
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + b64(mp4)}}])

t = res["image"]["resp"]
c = (t["content"] + t["reasoning"]).upper()
res["image"]["ok_text"] = "A100" in c
res["image"]["ok_colors"] = ("红" in t["content"] and "蓝" in t["content"])
res["video"]["ok_colors"] = sum(1 for k in ("红", "绿", "蓝") if k in res["video"]["resp"]["content"]) >= 2
res["video"]["ok_motion"] = any(k in res["video"]["resp"]["content"] for k in ("右", "移动", "滑动", "左"))

json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
for k in ("image", "video"):
    v = res[k]
    print(k.upper(), "usage=", v["resp"]["usage"], "latency=", v["resp"]["latency"])
    print("  Q:", v["question"])
    print("  A:", v["resp"]["content"][:300].replace("\n", " "))
print("saved", OUT)
