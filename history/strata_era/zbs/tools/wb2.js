const net = require('net');
const dns = require('dns');
const wsUrl = process.argv[2].replace(/^https:/, 'wss:').replace(/^http:/, 'ws:');
const listenPort = Number(process.argv[3] || 2222);
const PIN_HOST = process.env.PIN_HOST || '';
const PIN_IP = process.env.PIN_IP || '';
if (PIN_HOST && PIN_IP) {
  const origLookup = dns.lookup;
  dns.lookup = function (host, opts, cb) {
    if (host === PIN_HOST) {
      if (typeof opts === 'function') { cb = opts; opts = {}; }
      if (opts && opts.all) return process.nextTick(() => cb(null, [{ address: PIN_IP, family: 4 }]));
      return process.nextTick(() => cb(null, PIN_IP, 4));
    }
    return origLookup.apply(dns, arguments);
  };
  console.log('pin', PIN_HOST, '->', PIN_IP);
}
process.on('uncaughtException', (e) => console.error('uncaught', e && e.stack ? e.stack : e));
process.on('unhandledRejection', (e) => console.error('unhandled', e && e.stack ? e.stack : e));
net.createServer((sock) => {
  let closed = false;
  const ws = new WebSocket(wsUrl, ['binary']);
  ws.binaryType = 'arraybuffer';
  const shutdown = () => { if (closed) return; closed = true; try { ws.close(); } catch (_) {} try { if (!sock.destroyed) sock.destroy(); } catch (_) {} };
  sock.on('error', (e) => { console.error('sock', e && e.message); shutdown(); });
  sock.on('close', shutdown);
  sock.pause();
  ws.onopen = () => {
    if (closed || sock.destroyed) { try { ws.close(); } catch (_) {} return; }
    sock.on('data', (d) => {
      if (ws.readyState !== WebSocket.OPEN) return;
      ws.send(d);
      // 背压：WS 缓冲堆积时暂停读 socket，否则大文件传输会丢帧
      if (ws.bufferedAmount > 1 << 20) {
        sock.pause();
        const t = setInterval(() => {
          if (ws.readyState !== WebSocket.OPEN) { clearInterval(t); return; }
          if (ws.bufferedAmount < 1 << 19) { clearInterval(t); sock.resume(); }
        }, 20);
      }
    });
    sock.resume();
  };
  ws.onmessage = (e) => {
    if (closed || sock.destroyed) return;
    try {
      const buf = Buffer.from(e.data);
      if (!sock.write(buf)) { ws._paused = true; sock.once('drain', () => { ws._paused = false; }); }
    } catch (_) { shutdown(); }
  };
  ws.onclose = () => { if (!closed) { closed = true; try { if (!sock.destroyed) sock.destroy(); } catch (_) {} } };
  ws.onerror = (e) => { console.error('ws', e && e.message); shutdown(); };
}).listen(listenPort, '127.0.0.1', () => console.log('listening', listenPort, '->', wsUrl));
