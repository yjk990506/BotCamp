// Lets Mineflayer bots run faster than real time together with the server's /tick rate, and lets an environment tick them itself: three patches to lib/plugins/physics.js.
// 1. Clock: the env variable MC_SPEED multiplies the bot's physics clock (MC_SPEED=10 with "/tick rate 200" = 10x speed).
// 2. Respawn answer: after a death Mineflayer answers the server's respawn teleport 1.5 s of real time later, with the respawn position.
//    At 10x speed, and with a /tp right after the respawn, that late answer reaches the server in the middle of the next episode. When
//    the respawn point is near the arena the server accepts it and moves the living bot there. The patch cancels the late answer when a
//    newer teleport arrives and shortens the delay by MC_SPEED.
// 3. External tick: with the env variable MC_EXT_TICK set, the bot's physics does not run on its own timer; the environment calls
//    bot._extTick() for every tick, so each step lasts an exact number of ticks whatever the machine load (project 03).
// Run once after `npm install` (tested on mineflayer 4.39.0): node patch_mineflayer.js [path/to/physics.js]
const fs = require('fs');
const f = process.argv[2] || require.resolve('mineflayer/lib/plugins/physics.js');
let s = fs.readFileSync(f, 'utf8'), done = [];
const fail = (what) => { console.error(`physics.js changed (${what}); patch by hand`); process.exit(1); };

if (!s.includes('MC_SPEED')) {
  const a = 'timeAccumulator += deltaSeconds', b = 'setInterval(doPhysics, PHYSICS_INTERVAL_MS)';
  if (!s.includes(a) || !s.includes(b)) fail('clock');
  s = s.replace(a, `${a} * (Number(process.env.MC_SPEED) || 1)`).replace(b, 'setInterval(doPhysics, PHYSICS_INTERVAL_MS / (Number(process.env.MC_SPEED) || 1))');
  done.push('clock');
}
if (!s.includes('_delayedRespawnMove')) {
  const a = '    if (respawnTimer > 0 && Date.now() - respawnTimer < 2000) {', b = '      setTimeout(() => {\n        sendPacketPositionAndLook(delayedPos', c = '      }, 1500)';
  if (!s.includes(a) || !s.includes(b) || !s.includes(c)) fail('respawn answer');
  s = s.replace(a, `    if (bot._delayedRespawnMove) { clearTimeout(bot._delayedRespawnMove); bot._delayedRespawnMove = null }\n${a}`)
    .replace(b, '      bot._delayedRespawnMove = setTimeout(() => {\n        bot._delayedRespawnMove = null\n        sendPacketPositionAndLook(delayedPos')
    .replace(c, '      }, 1500 / Math.max(1, Number(process.env.MC_SPEED) || 1))');
  done.push('respawn answer');
}
if (!s.includes('MC_EXT_TICK')) {
  const a = "  bot.on('login', () => {\n    shouldUsePhysics = false\n";
  if (!s.includes(a) || !s.includes('function tickPhysics (now)')) fail('external tick');
  s = s.replace(a, `${a}    if (process.env.MC_EXT_TICK) { bot._extTick = () => tickPhysics(performance.now()); return }\n`);
  done.push('external tick');
}
if (!done.length) { console.log('already patched'); process.exit(0); }
fs.writeFileSync(f, s); console.log('patched', f, '(' + done.join(', ') + ')');
