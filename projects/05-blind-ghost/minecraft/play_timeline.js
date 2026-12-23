// Send RCON commands to the server: a .txt file (one command per line, sent at once) or an .anim.json timeline (commands per game tick, played at 20 ticks/s).
// usage: node play_timeline.js <file>      env: RCON_PASSWORD (required), RCON_PORT (default 25576), RCON_HOST (default 127.0.0.1)
const {Rcon} = require('rcon-client'); const fs = require('fs');
(async () => {
  if (!process.env.RCON_PASSWORD) throw new Error('set RCON_PASSWORD');
  const r = await Rcon.connect({host: process.env.RCON_HOST || '127.0.0.1', port: +(process.env.RCON_PORT || 25576), password: process.env.RCON_PASSWORD});
  const f = process.argv[2];
  if (f.endsWith('.txt')) { for (const c of fs.readFileSync(f, 'utf8').split('\n').filter(Boolean)) await r.send(c); r.end(); return; }
  const d = JSON.parse(fs.readFileSync(f)); const t0 = Date.now();
  for (let i = 0; i < d.ticks.length; i++) {
    for (const c of d.ticks[i]) await r.send(c);
    const w = t0 + (i + 1) * 50 - Date.now(); if (w > 0) await new Promise((s) => setTimeout(s, w));
  }
  console.log('late ms', Date.now() - t0 - d.ticks.length * 50); r.end();
})().catch((e) => { console.error(e.message); process.exit(1); });
