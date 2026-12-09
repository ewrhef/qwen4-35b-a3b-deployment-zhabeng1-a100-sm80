#!/usr/bin/env python3
"""Minimal SGLang-compatible mock for validating qapi without a GPU.

Set MOCK_POOL to emulate different KV pool sizes.
Dumps every outbound request body so we can verify brand injection / trimming.
"""
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG = os.environ.get("MOCK_LOG", "/home/<USER>/zbs/restore/mock_calls.log")
BODY = os.environ.get("MOCK_BODY", "/home/<USER>/zbs/restore/mock_body.log")
POOL = int(os.environ.get("MOCK_POOL", "738240"))

def log(line):
    with open(LOG, "a") as f:
        f.write(line + "\n")

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a):
        pass

    def _send_json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        log("GET " + self.path)
        if "model_info" in self.path or "server_info" in self.path:
            return self._send_json({
                "model_path": "/opt/models/coder390-int4-fixed",
                "model_name": "coder390",
                "context_length": 524288,
                "max_total_num_tokens": POOL,
                "max_running_requests": 16,
                "max_req_input_len": 524288,
            })
        if self.path.startswith("/v1/models"):
            return self._send_json({"object": "list", "data": [
                {"id": "coder390", "object": "model", "owned_by": "sglang",
                 "context_length": 524288}]})
        return self._send_json({"status": "ok"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw)
        except Exception:
            body = {}
        msgs = body.get("messages", [])
        log("POST %s stream=%s max_tokens=%s n_msgs=%d" % (
            self.path, body.get("stream"), body.get("max_tokens"), len(msgs)))
        with open(BODY, "a") as f:
            f.write(json.dumps({"path": self.path, "body": body}, ensure_ascii=False) + "\n")

        if self.path.rstrip("/").endswith("/render"):
            return self._send_json({"error": {"message": "Not Found"}}, code=404)

        if self.path.rstrip("/").endswith("/tokenize"):
            txt = body.get("prompt") or body.get("text") or ""
            if not txt:
                txt = json.dumps(body.get("messages") or [], ensure_ascii=False)
            n = max(1, len(txt) // 3)
            return self._send_json({"tokens": list(range(n)), "count": n,
                                    "max_model_len": 524288})

        if body.get("stream"):
            d = float(os.environ.get("MOCK_DELAY", "0") or 0)
            if d:
                time.sleep(d)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            def w(obj):
                data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
                self.wfile.write(hex(len(data))[2:].encode() + b"\r\n" + data + b"\r\n")
            for tok in ["思考", "过程"]:
                w({"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "coder390",
                   "choices": [{"index": 0, "delta": {"reasoning_content": tok}, "finish_reason": None}]})
            for tok in ["你好", "，世界"]:
                w({"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "coder390",
                   "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}]})
            w({"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "coder390",
               "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}})
            done = b"data: [DONE]\n\n"
            self.wfile.write(hex(len(done))[2:].encode() + b"\r\n" + done + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        return self._send_json({
            "id": "x", "object": "chat.completion", "created": 1, "model": "coder390",
            "choices": [{"index": 0, "message": {"role": "assistant",
                         "reasoning_content": "思考", "content": "你好，世界"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}})

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18000
    for p in (LOG, BODY):
        open(p, "w").close()
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
