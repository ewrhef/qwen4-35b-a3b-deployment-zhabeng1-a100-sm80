const WebSocket = require('ws');
const dns = require('dns');
const host = '<QUICK_TUNNEL_HOST>', ip = '<IP>';
const lookup = (h, o, cb) => {
  if (h === host) return (o && o.all) ? cb(null, [{ address: ip, family: 4 }]) : cb(null, ip, 4);
  return dns.lookup(h, o, cb);
};
const ws = new WebSocket('wss://' + host + '/', { lookup });
ws.on('open', () => { console.log('OPEN'); ws.send(JSON.stringify({cmd:'echo IN; hostname', timeout:20})); });
ws.on('message', (d) => { console.log('MSG', d.toString().slice(0,200)); process.exit(0); });
ws.on('error', (e) => { console.error('ERR', e.message); process.exit(1); });
setTimeout(() => { console.error('TIMEOUT'); process.exit(2); }, 20000);
