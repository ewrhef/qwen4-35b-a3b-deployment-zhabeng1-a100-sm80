import http.server,subprocess
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(s):
        c=s.rfile.read(int(s.headers.get('Content-Length',0))).decode()
        o=subprocess.run(['bash','-lc',c],capture_output=True,text=True).stdout
        s.send_response(200);s.send_header('Content-Length',str(len(o)));s.end_headers();s.wfile.write(o.encode())
    def log_message(s,*a): pass
http.server.ThreadingHTTPServer(('127.0.0.1',2222),H).serve_forever()
