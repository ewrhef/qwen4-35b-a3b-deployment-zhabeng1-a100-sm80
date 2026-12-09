const WebSocket = require('ws');
const url = process.env.WEXEC_URL;
const pinHost = process.env.PIN_HOST, pinIp = process.env.PIN_IP;
const cmd = process.argv[2] || 'echo hi';
const timeout = parseInt(process.argv[3] || '600', 10);
if (!url) { console.error('缺少 WEXEC_URL'); process.exit(5); }
const wsUrl = url.replace(/^https:/, 'wss:').replace(/\/$/, '');
const opts = (pinHost && pinIp) ? { lookup: (h, o, cb) => (h === pinHost ? cb(null, pinIp, 4) : require('dns').lookup(h, o, cb)) } : {};
const ws = new WebSocket(wsUrl, opts);
const t = setTimeout(() => { console.error('[wexec] timeout'); process.exit(2); }, (timeout + 20) * 1000);
ws.on('open', () => ws.send(JSON.stringify({ cmd, timeout })));
ws.on('message', (d) => {
  try { const r = JSON.parse(d.toString()); process.stdout.write(r.out || ''); if (r.rc !== 0) process.stderr.write('[rc=' + r.rc + ']\n'); clearTimeout(t); process.exit(r.rc === 0 ? 0 : 1); }
  catch (e) { console.error('bad response: ' + e.message); process.exit(3); }
});
ws.on('error', (e) => { console.error('[wexec] ws error: ' + e.message); clearTimeout(t); process.exit(4); });
