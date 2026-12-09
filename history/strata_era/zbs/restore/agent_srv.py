#!/usr/bin/env python3
"""Poll-based command channel exposed through the <GATEWAY_HOST> tunnel.

The GPU box only needs `curl` + `bash` - no cloudflared, no public ingress.
It polls /q/<token> for work, runs it, and posts the output to /r/<token>.
"""
import http.server, json, os, sys, time

TOK = sys.argv[1]
Q = "/tmp/cfx/q"
R = "/tmp/cfx/r"
os.makedirs(Q, exist_ok=True)
os.makedirs(R, exist_ok=True)
STATE = {"last_poll": 0.0, "gets": 0, "posts": 0}

class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def _send(self, code, body, ctype="text/plain; charset=utf-8"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = self.path
        if p.startswith("/health"):
            return self._send(200, json.dumps({
                "ok": True, "q": len(os.listdir(Q)), "r": len(os.listdir(R)),
                "last_poll_s": round(time.time() - STATE["last_poll"], 1) if STATE["last_poll"] else None,
                "gets": STATE["gets"], "posts": STATE["posts"]}), "application/json")
        if p.startswith("/q/"):
            if p[3:] != TOK:
                return self._send(404, "nf")
            STATE["last_poll"] = time.time(); STATE["gets"] += 1
            files = sorted(f for f in os.listdir(Q) if f.endswith(".cmd"))
            if not files:
                return self._send(200, "")
            f = os.path.join(Q, files[0])
            try:
                os.rename(f, f + ".taken")
            except Exception:
                return self._send(200, "")
            data = open(f + ".taken", encoding="utf-8", errors="ignore").read()
            try: os.unlink(f + ".taken")
            except Exception: pass
            return self._send(200, data)
        if p.startswith("/out/"):
            if p[5:] != TOK:
                return self._send(404, "nf")
            parts = []
            for fn in sorted(os.listdir(R)):
                try:
                    parts.append(open(os.path.join(R, fn), encoding="utf-8", errors="ignore").read())
                except Exception: pass
            return self._send(200, "\n---8<---\n".join(parts))
        return self._send(404, "nf")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(n) if n else b""
        p = self.path
        if p.startswith("/cmd/"):
            if p[5:] != TOK:
                return self._send(404, "nf")
            f = os.path.join(Q, "%020.6f.cmd" % time.time())
            open(f, "wb").write(body)
            return self._send(200, "queued")
        if p.startswith("/r/"):
            if p[3:] != TOK:
                return self._send(404, "nf")
            STATE["posts"] += 1
            f = os.path.join(R, "%020.6f.out" % time.time())
            open(f, "wb").write(body)
            return self._send(200, "ok")
        if p.startswith("/clear/"):
            if p[7:] != TOK:
                return self._send(404, "nf")
            for d in (Q, R):
                for fn in os.listdir(d):
                    try: os.unlink(os.path.join(d, fn))
                    except Exception: pass
            return self._send(200, "cleared")
        return self._send(404, "nf")

    def log_message(self, *a):
        pass

http.server.ThreadingHTTPServer(("127.0.0.1", 6220), H).serve_forever()
