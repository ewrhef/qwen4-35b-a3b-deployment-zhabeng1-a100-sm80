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
