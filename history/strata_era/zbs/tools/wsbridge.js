const net = require('net');
const dns = require('dns');

const wsUrl = process.argv[2].replace(/^https:/, 'wss:').replace(/^http:/, 'ws:');
const listenPort = Number(process.argv[3] || 2222);

const PIN_HOST = process.env.PIN_HOST || '';
const PIN_IPS = (process.env.PIN_IPS || process.env.PIN_IP || '').split(',').map(s => s.trim()).filter(Boolean);
const MAX_TRIES = Math.max(1, PIN_IPS.length);

if (PIN_HOST && PIN_IPS.length) {
  const origLookup = dns.lookup;
  dns.lookup = function (host, opts, cb) {
    if (host === PIN_HOST) {
      if (typeof opts === 'function') { cb = opts; opts = {}; }
      return process.nextTick(() => cb(null, PIN_IPS[0], 4));
    }
    return origLookup.apply(dns, arguments);
  };
  console.log(`dns pin: ${PIN_HOST} -> ${PIN_IPS.join(',')}`);
}

process.on('uncaughtException', (err) => console.error('uncaughtException', err && err.message ? err.message : err));
process.on('unhandledRejection', (err) => console.error('unhandledRejection', err && err.message ? err.message : err));

let rr = 0;
net.createServer((sock) => {
  let closed = false;
  // rotate edge IP per connection
  if (PIN_HOST && PIN_IPS.length > 1) {
    const ip = PIN_IPS[rr++ % PIN_IPS.length];
    const origLookup = dns.lookup;
    // temporary override for this connection is not possible; use global set
    PIN_IPS.unshift(PIN_IPS.pop()); // rotate order so lookup returns next ip
    void ip; void origLookup;
  }
  const ws = new WebSocket(wsUrl);
  ws.binaryType = 'arraybuffer';
  const shutdown = () => {
    if (closed) return;
    closed = true;
    try { ws.close(); } catch (_) {}
    try { if (!sock.destroyed) sock.destroy(); } catch (_) {}
  };
  sock.on('error', (err) => { console.error('sock err', err && err.message ? err.message : err); shutdown(); });
  sock.on('close', shutdown);
  sock.pause();
  ws.onopen = () => {
    if (closed || sock.destroyed) { try { ws.close(); } catch (_) {} return; }
    sock.on('data', (d) => { if (ws.readyState === WebSocket.OPEN) ws.send(d); });
    sock.resume();
  };
  ws.onmessage = (e) => { if (!closed && !sock.destroyed) { try { sock.write(Buffer.from(e.data)); } catch (_) { shutdown(); } } };
  ws.onclose = () => { if (!closed) { closed = true; try { if (!sock.destroyed) sock.destroy(); } catch (_) {} } };
  ws.onerror = (err) => { console.error('ws err', err && err.message ? err.message : err); shutdown(); };
}).listen(listenPort, '127.0.0.1', () => console.log(`listening 127.0.0.1:${listenPort} -> ${wsUrl}`));
