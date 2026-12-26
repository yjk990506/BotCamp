'use strict';
// Parkour runner on the REAL Minecraft server, driven tick by tick from Python (lab/pk_real_play.py) over JSON lines.
// The course is built with RCON at origin O (sim (x, y, z) = real (x, y, z) - O). Each step: Python sends controls + yaw,
// this file applies them, waits for Mineflayer's next physics tick (movement is computed by the bot and sent to the
// server, as in any real client) and returns the bot's state. Commands:
//   {cmd:"course", blocks:[[x,y,z],...]}   clear the area, place the blocks, teleport the bot to the pad, return state
//   {cmd:"step", forward, back, jump, sprint, left, right, yaw}   one game tick, returns state
//   {cmd:"clear"}   remove the last course
// usage: NODE_PATH=./node_modules RCON_PW=... node pk_real.js
const readline = require('readline');
const mineflayer = require('mineflayer');
const {Rcon} = require('rcon-client');
const OX = +(process.env.P_X || 12000), OY = +(process.env.P_Y || 120) - 64, OZ = +(process.env.P_Z || 0);
const PORT = +(process.env.P_PORT || 25566), RPORT = +(process.env.P_RCON || 25576), BLOCK = process.env.P_BLOCK || 'stone';
const BOT = process.env.P_BOT || 'Bot01';   // filming two lanes: one pk_real.js per bot
let rcon, bot, last = [], log = [];
// preview filming: P_NOBUILD=1 uses a course already built (lab/pk_set.py); P_CAMS = comma list of camera modes, course i uses mode i % n.
// The spectator BotCamp_RL is moved every tick with a smoothed follow camera.
const NOBUILD = !!process.env.P_NOBUILD, CAMS = (process.env.P_CAMS || '').split(',').filter(Boolean);
let ncourse = -1, cam = null, look = null, mode = null, wide = null;
const R = (c) => rcon.send(c);
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const tick = () => new Promise(r => bot.once('physicsTick', r));
const state = () => { const e = bot.entity; return {x: e.position.x - OX, y: e.position.y - OY, z: e.position.z - OZ, vx: e.velocity.x, vy: e.velocity.y, vz: e.velocity.z, on: e.onGround, jt: bot.jumpTicks || 0}; };

async function connect() {
  rcon = await Rcon.connect({host: '127.0.0.1', port: RPORT, password: process.env.RCON_PW});
  bot = mineflayer.createBot({host: '127.0.0.1', port: PORT, username: BOT, version: '1.21.4', viewDistance: 'tiny'});
  await new Promise((res, rej) => { bot.once('spawn', res); bot.once('error', rej); bot.once('kicked', rej); });
  await R(`gamemode survival ${BOT}`); await R(`effect give ${BOT} minecraft:saturation infinite 10 true`);
  await R(`effect give ${BOT} minecraft:resistance infinite 10 true`); await R('gamerule fallDamage false');
  await R(`forceload add ${OX - 40} ${OZ - 80} ${OX + 40} ${OZ + 10}`);
  // every physics tick of the bot, with the inputs it used (Mineflayer may run two ticks in one timer callback when late)
  bot.on('physicsTick', () => { const c = bot.controlState; const st = state();
    log.push({c: [+c.forward, +c.back, +c.jump, +c.sprint, bot.entity.yaw, +c.left, +c.right], s: st}); });
}

async function course(blocks) {
  ncourse++; cam = null; mode = CAMS.length ? CAMS[ncourse % CAMS.length] : null;
  if (!NOBUILD) {
    await clear();
    for (const [x, y, z] of blocks) await R(`setblock ${x + OX} ${y + OY} ${z + OZ} ${BLOCK}`);
    last = blocks;
  }
  const zs = blocks.map(b => b[2]); wide = {zmin: Math.min(...zs), zmax: Math.max(...zs)};
  bot.clearControlStates();
  for (let k = 0; k < 5; k++) {   // teleport onto the pad centre, facing -z, and wait until the bot stands still on it
    await R(`tp ${BOT} ${OX + 0.5} ${OY + 65} ${OZ + 0.5} 180 0`);
    for (let i = 0; i < 40; i++) { await tick(); const e = bot.entity; if (e.onGround && Math.abs(e.position.y - (OY + 65)) < 1e-6 && e.velocity.x === 0 && e.velocity.z === 0) break; }
    const s = state(); if (s.on && Math.abs(s.x - 0.5) < 1e-6 && Math.abs(s.z - 0.5) < 1e-6 && Math.abs(s.y - 65) < 1e-6) { log = []; return s; }
  }
  throw new Error('bot did not settle on the start pad: ' + JSON.stringify(state()));
}

async function clear() {
  for (const [x, y, z] of last) await R(`setblock ${x + OX} ${y + OY} ${z + OZ} air`);
  last = [];
}

async function step(m) {
  bot.entity.yaw = m.yaw; bot.entity.pitch = 0;
  bot.setControlState('forward', !!m.forward); bot.setControlState('back', !!m.back);
  bot.setControlState('jump', !!m.jump); bot.setControlState('sprint', !!m.sprint);
  bot.setControlState('left', !!m.left); bot.setControlState('right', !!m.right);
  await tick();
  if (mode) await camera(m.next);
  await sleep(0);   // let a second catch-up tick of the same callback (if any) land in the log before replying
  const out = state(); out.ticks = log; log = []; out.tw = Date.now() / 1000; return out;
}

// camera target (real coordinates) for each mode; nxt = next platform centre in sim coordinates
function camTarget(p, nxt) {
  const bx = p.x, by = p.y, bz = p.z;
  const nx = nxt ? nxt[0] + OX : bx, ny = nxt ? nxt[1] + OY : by, nz = nxt ? nxt[2] + OZ : bz - 4;
  switch (mode) {
    case 'behind': return {c: [bx + 1.2, by + 2.6, bz + 5.0], t: [(bx + nx) / 2, by + 0.8, (bz + nz) / 2]};
    case 'side':   return {c: [bx - 9, by + 1.8, bz - 1.5], t: [bx, by + 0.6, bz - 1.5]};
    case 'drone':  return {c: [bx + 4, by + 13, bz + 9], t: [bx, by, bz - 2]};
    case 'front':  return {c: [nx + 2.5, ny + 2.2, nz - 5], t: [bx, by + 1, bz]};
    case 'low':    return {c: [bx - 3.5, by - 2.5, bz - 4], t: [bx, by + 1.2, bz]};
    case 'wide': { const zc = OZ + (wide.zmin + wide.zmax) / 2; return {c: [OX - 24, OY + 74, zc + 6], t: [OX + 2, OY + 64, zc - 2], fixed: true}; }
  }
}
async function camera(nxt) {
  const e = bot.entity.position, T = camTarget(e, nxt);
  if (!cam || T.fixed) { cam = T.c.slice(); look = T.t.slice(); }
  else { const a = 0.18, b = 0.25; for (let i = 0; i < 3; i++) { cam[i] += a * (T.c[i] - cam[i]); look[i] += b * (T.t[i] - look[i]); } }
  const dx = look[0] - cam[0], dy = look[1] - cam[1], dz = look[2] - cam[2];
  const yaw = Math.atan2(-dx, dz) * 180 / Math.PI, pitch = -Math.atan2(dy, Math.hypot(dx, dz)) * 180 / Math.PI;
  await R(`tp BotCamp_RL ${cam[0].toFixed(3)} ${cam[1].toFixed(3)} ${cam[2].toFixed(3)} ${yaw.toFixed(2)} ${pitch.toFixed(2)}`);
}

const rl = readline.createInterface({input: process.stdin});
const queue = [];
let busy = false;
rl.on('line', (line) => { queue.push(line); pump(); });
async function pump() {
  if (busy) return; busy = true;
  while (queue.length) {
    const m = JSON.parse(queue.shift()); let out;
    try {
      if (!rcon) await connect();
      if (m.cmd === 'course') out = await course(m.blocks);
      else if (m.cmd === 'step') out = await step(m);
      else if (m.cmd === 'clear') { await clear(); out = {ok: 1}; }
      else if (m.cmd === 'stop') { bot.clearControlStates(); out = {ok: 1}; }   // run over: let go of all keys (a finished bot kept sprinting off the gold block)
      else out = {error: 'unknown cmd'};
    } catch (e) { out = {error: String(e && e.stack || e)}; }
    process.stdout.write(JSON.stringify(out) + '\n');
  }
  busy = false;
}
rl.on('close', async () => { try { await clear(); bot.quit(); await rcon.end(); } catch (e) {} process.exit(0); });
