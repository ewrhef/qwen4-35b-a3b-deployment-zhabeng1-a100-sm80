#!/usr/bin/env python3
"""本地 DNS 转发：UDP/TCP 53 -> DoT <IP>:853（集群 DNS 不通时用）"""
import socket, ssl, struct, threading

UPSTREAM = ("<IP>", 853)
SNI = "dns.alidns.com"
LISTEN = ("127.0.0.1", 53)
ctx = ssl.create_default_context()

def query(data):
    with socket.create_connection(UPSTREAM, timeout=5) as raw:
        with ctx.wrap_socket(raw, server_hostname=SNI) as s:
            s.sendall(struct.pack("!H", len(data)) + data)
            ln = s.recv(2)
            if len(ln) < 2:
                return b""
            n = struct.unpack("!H", ln)[0]
            buf = b""
            while len(buf) < n:
                c = s.recv(n - len(buf))
                if not c:
                    break
                buf += c
            return buf

def udp_server():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(LISTEN)
    while True:
        data, addr = s.recvfrom(4096)
        try:
            resp = query(data)
        except Exception:
            resp = b""
        if resp:
            s.sendto(resp, addr)

def tcp_server():
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(LISTEN)
    s.listen(50)
    while True:
        c, _ = s.accept()
        try:
            ln = c.recv(2)
            if len(ln) == 2:
                n = struct.unpack("!H", ln)[0]
                d = b""
                while len(d) < n:
                    x = c.recv(n - len(d))
                    if not x:
                        break
                    d += x
                r = query(d)
                if r:
                    c.sendall(struct.pack("!H", len(r)) + r)
        except Exception:
            pass
        finally:
            c.close()

if __name__ == "__main__":
    threading.Thread(target=tcp_server, daemon=True).start()
    udp_server()
