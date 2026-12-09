const net = require('net');
const dns = require('dns');
const wsUrl = process.argv[2].replace(/^https:/, 'wss:').replace(/^http:/, 'ws:');
const listenPort = Number(process.argv[3] || 2222);
const PIN_HOST = process.env.PIN_HOST || '';
const PIN_IPS = (process.env.PIN_IPS || '').split(',').map(s => s.trim()).filter(Boolean);
if (PIN_HOST && PIN_IPS.length) {
  const orig = dns.lookup;
  let i = 0;
  dns.lookup = function (host, opts, cb) {
    if (host === PIN_HOST) {
      if (typeof opts === 'function') { cb = opts; opts = {}; }
      const ip = PIN_IPS[i++ % PIN_IPS.length];
      return process.nextTick(() => cb(null, ip, 4));
    }
    return orig.apply(dns, arguments);
  };
  console.log('pin', PIN_HOST, '->', PIN_IPS.join(','));
}
process.on('uncaughtException', e => console.error('uncaught', e && e.message));
process.on('unhandledRejection', e => console.error('unhandled', e && e.message));
net.createServer((sock) => {
  let closed = false;
  const ws = new WebSocket(wsUrl);
  ws.binaryType = 'arraybuffer';
  const shutdown = () => { if (closed) return; closed = true; try { ws.close(); } catch (_) {} try { if (!sock.destroyed) sock.destroy(); } catch (_) {} };
  sock.on('error', (e) => { console.error('sock', e && e.message); shutdown(); });
  sock.on('close', shutdown); sock.pause();
  ws.onopen = () => { if (closed || sock.destroyed) { try { ws.close(); } catch (_) {} return; } sock.on('data', d => { if (ws.readyState === WebSocket.OPEN) ws.send(d); }); sock.resume(); };
  ws.onmessage = (e) => { if (!closed && !sock.destroyed) { try { sock.write(Buffer.from(e.data)); } catch (_) { shutdown(); } } };
  ws.onclose = () => { if (!closed) { closed = true; try { if (!sock.destroyed) sock.destroy(); } catch (_) {} } };
  ws.onerror = (e) => { console.error('ws', e && e.message); shutdown(); };
}).listen(listenPort, '127.0.0.1', () => console.log('listening', listenPort, '->', wsUrl));
