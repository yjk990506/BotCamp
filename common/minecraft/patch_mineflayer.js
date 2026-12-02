// Lets Mineflayer bots run faster than real time together with the server's /tick rate.
// The env variable MC_SPEED multiplies the bot's physics clock (MC_SPEED=10 with "/tick rate 200" = 10x speed).
// Run once after `npm install` (tested on mineflayer 4.39.0): node patch_mineflayer.js
const fs = require('fs');
const f = require.resolve('mineflayer/lib/plugins/physics.js');
let s = fs.readFileSync(f, 'utf8');
if (s.includes('MC_SPEED')) { console.log('already patched'); process.exit(0); }
const a = 'timeAccumulator += deltaSeconds', b = 'setInterval(doPhysics, PHYSICS_INTERVAL_MS)';
if (!s.includes(a) || !s.includes(b)) { console.error('physics.js changed; patch by hand'); process.exit(1); }
s = s.replace(a, `${a} * (Number(process.env.MC_SPEED) || 1)`).replace(b, 'setInterval(doPhysics, PHYSICS_INTERVAL_MS / (Number(process.env.MC_SPEED) || 1))');
fs.writeFileSync(f, s); console.log('patched', f);
