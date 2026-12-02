// Send console commands to a local Minecraft server over RCON.
// Usage: node rcon.js <rcon port> "<command>" ["<command>" ...]
// The password comes from RCON_PASSWORD (must match rcon.password in server.properties).
const {Rcon} = require('rcon-client');
(async () => {
  const [port, ...cmds] = process.argv.slice(2);
  const r = await Rcon.connect({host: '127.0.0.1', port: Number(port), password: process.env.RCON_PASSWORD || 'botcamp'});
  for (const c of cmds) console.log(`> ${c}\n${await r.send(c)}`);
  r.end();
})().catch((e) => { console.error(e.message); process.exit(1); });
