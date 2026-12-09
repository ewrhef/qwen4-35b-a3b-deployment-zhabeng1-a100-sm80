#!/usr/bin/env python3
"""nxec — 只用标准库的命令通道（不依赖 sshd / websockets / pip）

监听 127.0.0.1:2222，由 cloudflared quick tunnel 暴露。
用法:
  python3 /data/scripts/nxec.py --token <TOKEN> [--port 2222]
客户端:
  curl -s -X POST "https://<隧道>/x/<TOKEN>" -d '<命令>'
"""
import argparse, json, subprocess, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = ""

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") == "/ping":
            self._send(200, {"ok": True, "ts": int(time.time())})
        else:
            self._send(404, {"err": "not found"})

    def do_POST(self):
        if not self.path.startswith("/x/" + TOKEN):
            self._send(403, {"err": "forbidden"})
            return
        n = int(self.headers.get("Content-Length") or 0)
        cmd = self.rfile.read(n).decode("utf-8", "replace")
        try:
            p = subprocess.run(["/bin/bash", "-lc", cmd], capture_output=True,
                               timeout=1800, stdin=subprocess.DEVNULL)
            self._send(200, {"rc": p.returncode,
                             "out": (p.stdout + p.stderr).decode("utf-8", "replace")})
        except subprocess.TimeoutExpired:
            self._send(200, {"rc": 124, "out": "[timeout]"})
        except Exception as e:
            self._send(200, {"rc": 1, "out": "EXEC_ERROR: %r" % (e,)})

def main():
    global TOKEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", required=True)
    ap.add_argument("--port", type=int, default=2222)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    TOKEN = a.token
    srv = ThreadingHTTPServer((a.host, a.port), H)
    print("nxec listening on %s:%d" % (a.host, a.port), flush=True)
    srv.serve_forever()

if __name__ == "__main__":
    main()
