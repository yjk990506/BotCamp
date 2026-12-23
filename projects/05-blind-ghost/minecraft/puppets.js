// Join the server with the two players the timeline moves: Blind and Guide (GHOST). They do nothing themselves; the timeline teleports them.
// usage: node puppets.js [seconds online, default 600]      env: MC_PORT (default 25566)
const mineflayer = require('mineflayer');
for (const n of ['Blind', 'Guide']) {
  const b = mineflayer.createBot({host: '127.0.0.1', port: +(process.env.MC_PORT || 25566), username: n, version: '1.21.4'});
  b.on('error', (e) => console.log(n, String(e))); b.once('spawn', () => { b.physicsEnabled = false; console.log('online', n); });
}
setTimeout(() => process.exit(0), +(process.argv[2] || 600) * 1000);
