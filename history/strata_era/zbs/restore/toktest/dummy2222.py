import http.server
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        o=b'{"ok":true,"from":"control-box"}'
        self.send_response(200); self.send_header('Content-Length',str(len(o))); self.end_headers(); self.wfile.write(o)
    def do_POST(self):
        self.do_GET()
    def log_message(self,*a): pass
http.server.ThreadingHTTPServer(('127.0.0.1',2222),H).serve_forever()
