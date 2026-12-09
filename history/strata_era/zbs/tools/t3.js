const WebSocket = require('ws'); const dns = require('dns');
const host = '<QUICK_TUNNEL_HOST>', ip = '<IP>';
const lookup = (h,o,cb) => (h===host) ? ((o&&o.all)?cb(null,[{address:ip,family:4}]):cb(null,ip,4)) : dns.lookup(h,o,cb);
const ws = new WebSocket('wss://'+host+'/', { lookup });
ws.on('open', () => { console.log('OPEN'); ws.send(JSON.stringify({cmd:'echo IN; hostname; date -u +%H:%M', timeout:15})); });
ws.on('message', d => { console.log('MSG:', d.toString().slice(0,400)); process.exit(0); });
ws.on('close', (c) => { console.log('CLOSE', c); process.exit(1); });
ws.on('error', e => { console.log('ERR', e.message); process.exit(2); });
setTimeout(()=>{ console.log('NO_REPLY'); process.exit(3); }, 20000);
