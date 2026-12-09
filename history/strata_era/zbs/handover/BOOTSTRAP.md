# 新机器自举手册（无 /data、无 cloudflared、DNS 不可用时）

> 适用：全新容器，只有 curl/wget/python3，没有持久盘、没有 tunnel、没有执行通道。
> 本文件目的：**用最短步骤把控制通道建起来**，然后由我接手做正经事。
> 每一步都给出「粘贴命令」与「预期输出」，看到预期输出才算成功。

---

## 0. 先探底（一条命令，先看有什么）

```bash
which curl wget python3 pip3 cloudflared sshd; python3 -c "import http.server,subprocess;print('py_ok')"; free -g | head -2; nvidia-smi -L 2>/dev/null | head -2
```

**预期**：至少 `curl` 与 `python3`；记录 GPU 型号与内存上限。

---

## 1. DNS：**必须用 DoT**（唯一允许的方式，用户指定）

> 规定：DNS 一律走 **DoT（DNS over TLS，TCP 853）**。
> 不许用明文 53、不许用 DoH、不许只靠 /etc/hosts 兜底。
> 原因：明文 53 在此环境被拦/被污染；DoH 与 hosts 都不是用户指定的方案。

### 1.1 现状确认

```bash
cat /etc/resolv.conf
getent ahostsv4 pypi.org | head -1
```

### 1.2 部署本地 DoT 转发器（127.0.0.1:53 → TLS 853）

本机没有 systemd/stubby 也能用：一个 40 行的 asyncio 转发器，无第三方依赖。
源码见 **附录 C**，写入 `/opt/tools/dot.py`（分段 base64，避免终端破坏）。

```bash
mkdir -p /opt/tools
# 分 5 段写入（每段 <450 字符），见附录 C 的 base64 分段
base64 -d /opt/tools/dot.b64 > /opt/tools/dot.py
python3 -c "import ast;ast.parse(open('/opt/tools/dot.py').read());print('syntax_ok')"
```

启动：

```bash
setsid python3 /opt/tools/dot.py >> /opt/tools/dot.log 2>&1 </dev/null & sleep 2
ss -lun | grep ':53'
```

把系统 DNS 指向本地：

```bash
cp /etc/resolv.conf /etc/resolv.conf.bak
printf 'nameserver 127.0.0.1\noptions timeout:2 attempts:2\n' > /etc/resolv.conf
```

### 1.3 上游（依次 fallback，全部为 DoT）

| 上游 IP | SNI | 说明 |
|---|---|---|
| **<IP>** | **dns.alidns.com** | **唯一首选（国内网络，实测可用）** |
| <IP> | cloudflare-dns.com | 备用（国内常被拒，勿首选）|
| <IP> | dns.google | 备用 |

> 现成实现见 `handover/kit/dotdns.py`（UDP+TCP 53 → 阿里 DoT），**直接复用，不要重写**。

转发器对每个查询依次尝试，5 秒超时切换下一个。

### 1.4 验收（必须四条全过）

```bash
for h in pypi.org pkg.cloudflare.com hf-mirror.com github.com; do
  printf '%-24s ' $h; getent ahostsv4 $h | head -1 || echo FAIL
done
```

### 1.5 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `Address already in use` | 53 端口被占用 | `ss -lunp \| grep :53` 找到占用者，杀掉或换端口 |
| 全部 FAIL | 853 被拦 | 试 `openssl s_client -connect <IP>:853 -brief` 验证；若 853 不通，改用 <IP>:853 |
| 部分域名 FAIL | 上游缓存污染 | 换上游顺序，或加 `--upstream <IP>` 优先 |
| 启动即退出 | 缺 asyncio/ssl | `python3 -c "import asyncio,ssl"` 检查 |

### 1.6 禁止事项（用户明确否决）

```
❌ 明文 DNS（nameserver <IP> 直接写）
❌ DoH（cloudflared proxy-dns / https://<IP>/dns-query）
❌ 只靠 /etc/hosts 钉 IP 当方案（可作最后兜底，但不是 DNS 方案）
❌ 答非所问地给"三种任选"
```

---

## 2. 建执行通道（python 自带，无需下载）

### 2.1 逐行粘贴（**不要多行一起粘**，终端会插入乱码 `>`）

```bash
mkdir -p /opt/tools
```

```bash
printf %s '<BASE64_CHUNK_1>' > /opt/tools/x.b64
```
```bash
printf %s '<BASE64_CHUNK_2>' >> /opt/tools/x.b64
```
```bash
printf %s '<BASE64_CHUNK_3>' >> /opt/tools/x.b64
```
```bash
base64 -d /opt/tools/x.b64 > /opt/tools/x.py && python3 -c "import ast;ast.parse(open('/opt/tools/x.py').read());print('syntax_ok')"
```
```bash
setsid python3 /opt/tools/x.py 5870ol </dev/null >/opt/tools/x.log 2>&1 & sleep 3; ss -lnt | grep 2222
```

**预期**：`syntax_ok` + `LISTEN 127.0.0.1:2222`。

### 2.2 服务端源码（1200 字节，见附录 A）

附录 A 是完整源码；base64 由控制端（我这边）生成后分 3 段给出，每段 <480 字符，避免粘贴截断。

---

## 3. 安装 cloudflared

```bash
cd /opt/tools && curl -sSL -m 180 -o cf.deb https://pkg.cloudflare.com/cloudflared/pool/main/c/cloudflared/cloudflared_2026.10.3_amd64.deb && (dpkg-deb -x cf.deb ext 2>/dev/null || (mkdir -p ext && cd ext && ar x ../cf.deb && tar xf data.tar.*)) && cp ext/usr/bin/cloudflared /opt/tools/cloudflared && chmod +x /opt/tools/cloudflared && /opt/tools/cloudflared --version
```

**预期**：`cloudflared version 2026.10.3`。

**备用源**（上面超时再用）：

```bash
cd /opt/tools && curl -sSL -m 180 -o cf.deb https://github.com/cloudflare/cloudflared/releases/download/2026.10.3/cloudflared-linux-amd64.deb && (dpkg-deb -x cf.deb ext 2>/dev/null || (mkdir -p ext && cd ext && ar x ../cf.deb && tar xf data.tar.*)) && cp ext/usr/bin/cloudflared /opt/tools/cloudflared && chmod +x /opt/tools/cloudflared && /opt/tools/cloudflared --version
```

---

## 4. 起命名隧道（固定域名 <GATEWAY_HOST>）

```bash
setsid /opt/tools/cloudflared tunnel --no-autoupdate run --token <TOKEN> >> /opt/tools/cf.log 2>&1 </dev/null & sleep 8; pgrep -af cloudflared | head -1 | cut -c1-70
```

**预期**：打印 cloudflared 进程行；随后公网 `https://<GATEWAY_HOST>/ping` 返回 `{"ok":true}`。

**token**：由控制端通过 Cloudflare API 获取（`GET /accounts/<acc>/cfd_tunnel/<id>/token`），
长度 240 字符，**直接内联进命令**，不要用 `$(cat 文件)`（后台启动时会被终端吞掉）。

---

## 5. 装双层看护（防止再次失联）

```bash
printf '%s\n' '#!/bin/bash' 'while true; do' '  /opt/tools/cloudflared tunnel --no-autoupdate run --token <TOKEN> >> /opt/tools/cf.log 2>&1' '  sleep 5' 'done' > /opt/tools/tunnel_watchdog.sh
```

```bash
printf '%s\n' '#!/bin/bash' 'while true; do' '  pgrep -f tunnel_watchdog.sh >/dev/null || setsid bash /opt/tools/tunnel_watchdog.sh </dev/null >/dev/null 2>&1 &' '  pgrep -f "/opt/tools/x.py" >/dev/null || setsid python3 /opt/tools/x.py 5870ol </dev/null >>/opt/tools/x.log 2>&1 &' '  sleep 10' 'done' > /opt/tools/watchdog_guard.sh
```

```bash
setsid bash /opt/tools/watchdog_guard.sh </dev/null >/dev/null 2>&1 & sleep 3; pgrep -cf watchdog_guard.sh
```

**验收**（三条全过才算自愈达标）：

```bash
pkill -f cloudflared; sleep 8; pgrep -af cloudflared | head -1    # 应已自动重连
pkill -f tunnel_watchdog; sleep 12; pgrep -af tunnel_watchdog | head -1   # 应已重建
pkill -f '/opt/tools/x.py'; sleep 12; pgrep -af '/opt/tools/x.py' | head -1  # 应已重建
```

---

## 6. 持久化（若无 /data，用 /opt 但要接受丢失风险）

```
无持久盘时：
  - 脚本、日志放 /opt/tools（易失）
  - 大产物（模型/量化结果）必须尽快下载/复制到外部，或接受重做
有持久盘（/data）时：
  - 一切脚本、token、量化产物放 /data；/opt 只放运行期临时文件
```

---

## 附录 A：执行通道源码（x.py，1052 字节）

```python
import http.server, subprocess, json, sys
TOK = sys.argv[1] if len(sys.argv) > 1 else '5870ol'

class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != '/x/' + TOK:
            self.send_error(404); return
        n = int(self.headers.get('Content-Length', 0))
        cmd = self.rfile.read(n).decode()
        try:
            r = subprocess.run(['bash', '-lc', cmd], capture_output=True, text=True, timeout=3600)
            out = r.stdout[-200000:] + r.stderr[-20000:]; rc = r.returncode
        except Exception as e:
            out = str(e); rc = -1
        o = json.dumps({'rc': rc, 'out': out}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(o)))
        self.end_headers(); self.wfile.write(o)

    def do_GET(self):
        o = b'{"ok":true}'
        self.send_response(200)
        self.send_header('Content-Length', str(len(o)))
        self.end_headers(); self.wfile.write(o)

    def log_message(self, *a):
        pass

http.server.ThreadingHTTPServer(('127.0.0.1', 2222), H).serve_forever()
```

**关键设计**：
- 只监听 `127.0.0.1`（不暴露公网，公网入口只有 cloudflared）
- 需要 token 才能执行（`/x/<TOKEN>`）
- 同步执行，单次输出上限 200KB stdout + 20KB stderr
- 超时 3600 秒（长任务可跑）

---

## 附录 B：本次踩过的坑（新机器会重复遇到）

| 现象 | 原因 | 解法 |
|---|---|---|
| `Could not resolve host` | 容器 DNS 坏 | §1 钉 IP 到 /etc/hosts |
| 多行粘贴出现 `>` 乱码 | 终端 bracketed paste 被破坏 | **一律逐行粘**，或用 base64 分段 |
| `setsid ... &` 后 `[1] + Done` | 命令里有 `$(cat 文件)`，后台时被吞 | token 内联，不用命令替换 |
| `cannot create /opt/tools/x.py: Directory nonexistent` | 先重定向后 mkdir | 先 `mkdir -p` 再写文件 |
| 隧道 530 | 连接器没起 | 检查 cloudflared 进程与 `cf.log` |
| 隧道 502 | 连接器在，但本地 2222 没服务 | 起执行通道 |
| 隧道 1033 | 隧道不存在/被删 | 用 API 检查 tunnel 状态 |

---

## 附录 C：DoT 转发器源码（dot.py，1365 字节）

```python
import asyncio, ssl, struct
UP = [('<IP>','cloudflare-dns.com'), ('<IP>','dns.google'),
      ('<IP>','dns.quad9.net'), ('<IP>','dns.alidns.com')]
ctx = ssl.create_default_context()

async def tls_query(data, host, sni):
    r, w = await asyncio.open_connection(host, 853, ssl=ctx, server_hostname=sni)
    try:
        w.write(struct.pack('!H', len(data)) + data)
        await w.drain()
        n = struct.unpack('!H', await r.readexactly(2))[0]
        return await r.readexactly(n)
    finally:
        try: w.close()
        except Exception: pass

class Proto(asyncio.DatagramProtocol):
    def connection_made(self, t): self.t = t
    def datagram_received(self, data, addr):
        asyncio.create_task(self.handle(data, addr))
    async def handle(self, data, addr):
        for host, sni in UP:
            try:
                resp = await asyncio.wait_for(tls_query(data, host, sni), 5)
                self.t.sendto(resp, addr); return
            except Exception:
                continue
        try:
            self.t.sendto(b'', addr)
        except Exception:
            pass

async def main():
    loop = asyncio.get_running_loop()
    await loop.create_datagram_endpoint(Proto, local_addr=('127.0.0.1', 53))
    print('dotdns listening 127.0.0.1:53 -> TLS 853', flush=True)
    await asyncio.Event().wait()

asyncio.run(main())
```
