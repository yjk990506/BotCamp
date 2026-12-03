// 1 AI vs 100 zombies, for RL. Python talks to this over stdin/stdout (one JSON per line).
// K arenas (24x24, barrier walls), one bot per arena with an iron sword, iron axe, bow + arrows, shield and cobblestone.
// Zombies arrive in growing waves (3, 5, 7, ... up to TOTAL). Episode ends when the bot dies, all TOTAL zombies are dead,
// or MAX_STEPS pass. One step = REPEAT physics ticks (0.1 s of game time).
// Actions: [move 0-6, jump 0-1, turn 0-4, use 0-6]; use: 0 none, 1 melee hit, 2 hold sword, 3 hold axe, 4 bow (draw, release
// once charged), 5 place a cobblestone under yourself (jump + block = pillar up), 6 raise shield.
// Assists (decided by us, not learned): a melee hit lands on the zombie closest to the crosshair within reach; a released arrow
// is pitched toward the zombie closest to the crosshair (yaw stays the agent's own; on a pillar a zombie right below is also
// taken, yaw included); blocks are placed with /setblock.
const mineflayer = require('mineflayer');
const {Rcon} = require('rcon-client');
const readline = require('readline');
const fs = require('fs');

const REPEAT = 2, HALF = 12, GAP = 60, X0 = 3000, Y = -60;
const TOTAL = Number(process.env.Z_TOTAL || 100), MAX_STEPS = Number(process.env.Z_STEPS || 1200), WAVE_EVERY = Number(process.env.Z_WAVE || 100);
const HIT_REW = Number(process.env.Z_HIT || 0.15), MELEE_REW = Number(process.env.Z_MELEE || 0.3);   // v2c: arrows per hurt zombie; melee scaled by charge
// Z_KIT=basic (v5, 2026-12-02): iron sword + shield only, no armor, no strength; natural regeneration on and never hungry (= the normal
// game for a fed player). Default kit = v1-v4. Z_SCRIPT=1: a hand-written policy replaces the actions (feasibility check, not RL).
const KIT = process.env.Z_KIT || 'full', SCRIPT = !!process.env.Z_SCRIPT;
// Z_REW (v5 story stages): 'survive' = +SURV per step alive, -3 on death (nothing for kills); 'fight' = survive + v3 combat reward
// (+1 per kill, melee reward scaled by attack charge, -0.5 x damage/20, +3 for clearing all); 'v3' (default) = combat reward only.
// Z_TIMEPEN = cost per step (makes slow, kiting wins worth less). Per-episode results go out in info.eps.
const REW_MODE = process.env.Z_REW || 'v3', SURV = Number(process.env.Z_SURV || 0.01), TIMEPEN = Number(process.env.Z_TIMEPEN || 0);
const ALIVE_CAP = 30, ARROWS = 32, BLOCKS = 24, KZ = 8;
const MOVES = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1]];
const TURNS = [-0.5, -0.17, 0, 0.17, 0.5];
const OBS = 18 + KZ * 5 + 2;
const MCPORT = Number(process.env.MC_PORT || 25565), RCPORT = Number(process.env.RCON_PORT || 25575), RECORD = !!process.env.Z_RECORD;
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
const log = (...a) => process.stderr.write(a.join(' ') + '\n');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let rcon, K = 0, bots = [], arenas = [];
const ARENA0 = Number(process.env.Z_ARENA0 || 0);   // first arena slot of this worker (several workers share one server)
const cx = (i) => X0 + (i + ARENA0) * GAP;
const inArena = (i, p) => Math.abs(p.x - cx(i)) <= HALF + 1 && Math.abs(p.z) <= HALF + 1 && p.y > Y - 3 && p.y < Y + 20;
const zombiesOf = (i) => Object.values(bots[i].entities).filter((e) => e.name === 'zombie' && e.isValid !== false && inArena(i, e.position));

async function buildArena(i) {
  const x = cx(i), H = HALF + 1;
  await rcon.send(`forceload add ${x - 32} -32 ${x + 32} 32`); await sleep(150);
  await rcon.send(`fill ${x - H} ${Y} -${H} ${x + H} ${Y + 14} ${H} air`);
  await rcon.send(`fill ${x - H} ${Y - 1} -${H} ${x + H} ${Y - 1} ${H} smooth_stone`);
  for (const [a, b] of [[`${x - H} ${Y} -${H}`, `${x + H} ${Y + 14} -${H}`], [`${x - H} ${Y} ${H}`, `${x + H} ${Y + 14} ${H}`],
    [`${x - H} ${Y} -${H}`, `${x - H} ${Y + 14} ${H}`], [`${x + H} ${Y} -${H}`, `${x + H} ${Y + 14} ${H}`]]) await rcon.send(`fill ${a} ${b} barrier`);
  if (process.env.Z_PRETTY) {   // looks only (recording): same collision shape - full blocks swapped for full blocks
    await rcon.send(`fill ${x - H} ${Y - 1} -${H} ${x + H} ${Y - 1} ${H} grass_block`);
    for (const [a, b] of [[`${x - H} ${Y} -${H}`, `${x + H} ${Y + 1} -${H}`], [`${x - H} ${Y} ${H}`, `${x + H} ${Y + 1} ${H}`],
      [`${x - H} ${Y} -${H}`, `${x - H} ${Y + 1} ${H}`], [`${x + H} ${Y} -${H}`, `${x + H} ${Y + 1} ${H}`]]) await rcon.send(`fill ${a} ${b} stone_bricks`);
  }
}
const box = (i) => `x=${cx(i) - HALF - 1},y=${Y - 2},z=${-HALF - 1},dx=${2 * HALF + 2},dy=24,dz=${2 * HALF + 2}`;

async function resetArena(i) {
  const A = arenas[i], b = bots[i], x = cx(i);
  await rcon.send(`kill @e[type=!player,tag=!cam,${box(i)}]`);
  await rcon.send(`fill ${x - HALF} ${Y} -${HALF} ${x + HALF} ${Y + 13} ${HALF} air replace cobblestone`);
  if (b.health <= 0) { const back = new Promise((r) => { b.once('spawn', r); setTimeout(r, 3000); }); try { b.respawn(); } catch (e) {} await back; await sleep(30); }
  const n = b.username;
  await rcon.send(`clear ${n}`);
  const kit = KIT === 'basic' ? [`item replace entity ${n} hotbar.0 with minecraft:iron_sword[unbreakable={}]`, `item replace entity ${n} weapon.offhand with minecraft:shield[unbreakable={}]`,
    `tp ${n} ${x} ${Y} 0 ${(Math.random() * 360 - 180).toFixed(0)} 0`, `effect give ${n} minecraft:instant_health 1 10 true`, `effect give ${n} minecraft:saturation infinite 0 true`] : null;
  for (const c of kit || [`item replace entity ${n} hotbar.0 with minecraft:iron_sword[unbreakable={}]`, `item replace entity ${n} hotbar.1 with minecraft:iron_axe[unbreakable={}]`,
    `item replace entity ${n} hotbar.2 with minecraft:bow[unbreakable={},enchantments={levels:{"minecraft:power":4}}]`, `item replace entity ${n} hotbar.3 with minecraft:cobblestone ${BLOCKS}`,
    `item replace entity ${n} inventory.0 with minecraft:arrow ${ARROWS}`, `item replace entity ${n} weapon.offhand with minecraft:shield[unbreakable={}]`,
    `item replace entity ${n} armor.chest with minecraft:iron_chestplate[unbreakable={}]`, `item replace entity ${n} armor.head with minecraft:iron_helmet[unbreakable={}]`,
    `item replace entity ${n} armor.legs with minecraft:iron_leggings[unbreakable={}]`, `item replace entity ${n} armor.feet with minecraft:iron_boots[unbreakable={}]`,
    `tp ${n} ${x} ${Y} 0 ${(Math.random() * 360 - 180).toFixed(0)} 0`, `effect give ${n} minecraft:instant_health 1 10 true`, `effect give ${n} minecraft:saturation 1 255 true`, `effect give ${n} minecraft:strength infinite 1 true`]) await rcon.send(c);
  for (const k of ['forward', 'back', 'left', 'right', 'jump', 'sprint']) b.setControlState(k, false);
  try { b.deactivateItem(); } catch (e) {}
  b.setQuickBarSlot(0);
  b._died = false;
  Object.assign(A, {t: 0, spawned: 0, wave: 0, kills: 0, prevHp: 20, held: 0, draw: -1, shield: false, arrows: ARROWS, blocks: BLOCKS, pillar: null,
    waitReset: 4, hits: 0, lastSwing: -99, meleeRew: 0, meleeStep: false, ev: [], placed: [], uses: [0, 0, 0, 0, 0, 0, 0], shots: 0, known: new Set()});
}

async function spawnWave(i) {
  const A = arenas[i], b = bots[i], x = cx(i);
  const n = Math.min(3 + 2 * A.wave, TOTAL - A.spawned, ALIVE_CAP - zombiesOf(i).length);
  A.wave++;
  for (let k = 0; k < n; k++) {
    let px, pz;
    for (let tries = 0; tries < 20; tries++) {   // on the edge, at least 8 blocks from the bot
      const side = Math.floor(Math.random() * 4), u = (Math.random() * 2 - 1) * (HALF - 1);
      [px, pz] = side === 0 ? [x - HALF + 1, u] : side === 1 ? [x + HALF - 1, u] : side === 2 ? [x + u, -HALF + 1] : [x + u, HALF - 1];
      if (!b.entity || Math.hypot(px - b.entity.position.x, pz - b.entity.position.z) > 8) break;
    }
    await rcon.send(`summon zombie ${px.toFixed(1)} ${Y} ${pz.toFixed(1)} {IsBaby:0b,PersistenceRequired:1b,CanPickUpLoot:0b,CanBreakDoors:0b,attributes:[{id:"minecraft:spawn_reinforcements",base:0.0}]}`);
    A.spawned++;
  }
}

function local(b, dx, dz) { const y = b.entity.yaw, fx = -Math.sin(y), fz = -Math.cos(y); return [dx * fx + dz * fz, dx * -fz + dz * fx]; }
function crosshairTarget(i, reach, minCos, minDist = 0) {
  const b = bots[i], e = b.entity; let best = null, bc = minCos;
  for (const z of zombiesOf(i)) {
    const dx = z.position.x - e.position.x, dz = z.position.z - e.position.z, d = Math.hypot(dx, dz);
    const [a] = local(b, dx, dz), c = a / Math.max(1e-3, d);
    if (d < reach && d >= minDist && c > bc) { bc = c; best = z; }
  }
  return best;
}

function features(i) {
  const A = arenas[i], b = bots[i], e = b.entity;
  if (!e) return new Array(OBS).fill(0);
  const [va, vr] = local(b, e.velocity.x, e.velocity.z), [pa, pr] = local(b, e.position.x - cx(i), e.position.z);
  const f = [b.health / 20, (e.position.y - Y) / 8, va, vr, e.velocity.y, e.onGround ? 1 : 0, A.held === 0 ? 1 : 0, A.held === 1 ? 1 : 0, A.held === 2 ? 1 : 0,
    A.draw >= 0 ? Math.min(1, (A.t - A.draw) / 10) : 0, A.arrows / ARROWS, A.blocks / BLOCKS, A.shield ? 1 : 0, 1 - A.t / MAX_STEPS, A.kills / TOTAL, pa / HALF, pr / HALF, A.wave / 10];
  const zs = zombiesOf(i).map((z) => { const dx = z.position.x - e.position.x, dz = z.position.z - e.position.z; return {z, dx, dz, dy: z.position.y - e.position.y, d: Math.hypot(dx, dz)}; }).sort((p, q) => p.d - q.d);
  for (let k = 0; k < KZ; k++) {
    const q = zs[k]; if (!q) { f.push(0, 0, 0, 0, 0); continue; }
    const [a, r] = local(b, q.dx, q.dz); f.push(a / 16, r / 16, q.d / 16, q.dy / 4, 1);
  }
  f.push(zs.length / ALIVE_CAP, A.spawned / TOTAL);
  return f;
}

async function apply(i, act) {
  const A = arenas[i], b = bots[i], e = b.entity;
  if (!e || b.health <= 0) return;
  if (SCRIPT) act = scripted(i);
  const [mv, jump, turn, use] = act, [fw, st] = MOVES[mv];
  A.uses[use]++;
  b.setControlState('forward', fw > 0); b.setControlState('back', fw < 0); b.setControlState('right', st > 0); b.setControlState('left', st < 0);
  b.setControlState('sprint', fw > 0 && A.draw < 0 && !A.shield); b.setControlState('jump', !!jump || A.pillar !== null);
  b.look(e.yaw + TURNS[turn], 0, true);
  // shield: held only while chosen
  const drawing = A.draw >= 0;
  if (use === 6 && !A.shield && !drawing) { b.activateItem(true); A.shield = true; }
  else if (use !== 6 && A.shield) { b.deactivateItem(); A.shield = false; }
  if ((use === 2 || use === 3) && !drawing) { A.held = use - 2; b.setQuickBarSlot(A.held); }
  if (use === 1 && A.held !== 2 && !drawing) {
    const z = crosshairTarget(i, 3.2, 0.5);
    const cd = A.held === 1 ? 20 : 12.5, c = Math.min(1, ((A.t - A.lastSwing) * REPEAT + 0.5) / cd);   // attack charge, ticks
    A.lastSwing = A.t;
    if (z) { b.attack(z); A.meleeRew += MELEE_REW * (0.2 + 0.8 * c * c) ** 2; A.meleeStep = true; } else b.swingArm();
    A.ev.push(['swing']);
  }
  // v2: one press starts a full draw; it keeps drawing on its own and releases after 10 steps (moving/turning still allowed);
  // while drawing, the other uses are ignored (v2b: cancelling made shots almost impossible to complete)
  if (use === 4 && A.draw < 0 && A.arrows > 0) {
    if (A.held !== 2) { A.held = 2; b.setQuickBarSlot(2); }
    b.activateItem(); A.draw = A.t;
  }
  if (A.draw >= 0 && A.t - A.draw >= 10) {
    {
      const high = e.position.y - Y > 1.5;
      let z = crosshairTarget(i, 30, 0.85, high ? 2.5 : 0), yaw = e.yaw;
      if (!z && high) {   // up on a pillar: also take a zombie right below (the agent has no pitch control); not straight down, those arrows hit the pillar's own edge
        z = zombiesOf(i).filter((q) => { const hd = Math.hypot(q.position.x - e.position.x, q.position.z - e.position.z); return hd > 2.5 && hd < 10; }).sort((p, q) => p.position.distanceTo(e.position) - q.position.distanceTo(e.position))[0];
        if (z) yaw = Math.atan2(-(z.position.x - e.position.x), -(z.position.z - e.position.z));
      }
      if (z) { const h = Math.hypot(z.position.x - e.position.x, z.position.z - e.position.z); await b.look(yaw, Math.atan2(z.position.y + 1.0 - (e.position.y + 1.62) + h * h * 0.004, h), true); }
      if (process.env.Z_DEBUG) log('shot', i, 'target', z ? `${(z.position.x - e.position.x).toFixed(1)},${(z.position.y - e.position.y).toFixed(1)},${(z.position.z - e.position.z).toFixed(1)}` : 'none', 'pitch', b.entity.pitch.toFixed(2), 'zombies', zombiesOf(i).length, 'h', (e.position.y - Y).toFixed(2));
      b.deactivateItem(); A.draw = -1; A.arrows--; A.shots++; A.ev.push(['shot']);
      b.look(b.entity.yaw, 0, true);
    }
  }
  if (use === 5 && !drawing && A.blocks > 0 && A.pillar === null && e.onGround) { A.pillar = {y0: Math.floor(e.position.y + 0.01), x: Math.floor(e.position.x), z: Math.floor(e.position.z), t: A.t}; }
}

// hand-written policy for the feasibility check: face the nearest zombie, hit when the sword is charged, shield up in between
// when something is close, back off from crowds and away from walls
function scripted(i) {
  const A = arenas[i], b = bots[i], e = b.entity, x0 = cx(i);
  const zs = zombiesOf(i).map((z) => { const dx = z.position.x - e.position.x, dz = z.position.z - e.position.z; return {dx, dz, d: Math.hypot(dx, dz)}; }).sort((p, q) => p.d - q.d);
  const pick = (want) => { let best = 2, bd = 9; TURNS.forEach((t, k) => { let dd = want - t; while (dd > Math.PI) dd -= 2 * Math.PI; while (dd < -Math.PI) dd += 2 * Math.PI; if (Math.abs(dd) < bd) { bd = Math.abs(dd); best = k; } }); return best; };
  // desired world direction of travel (dx, dz)
  let vx = 0, vz = 0;
  const px = e.position.x - x0, pz = e.position.z;
  if (!zs.length) { vx = -px; vz = -pz; }
  else {
    const near = zs.filter((q) => q.d < 4.5);
    for (const q of near) { vx -= q.dx / (q.d * q.d + 0.3); vz -= q.dz / (q.d * q.d + 0.3); }   // away from the close ones
    if (zs[0].d > 3.2 && near.length <= 1) { vx += zs[0].dx; vz += zs[0].dz; }                    // go fight a lone one
    const wall = (u) => (Math.abs(u) > HALF - 3.5 ? -Math.sign(u) * (Math.abs(u) - (HALF - 3.5)) * 1.5 : 0);
    vx += wall(px); vz += wall(pz);
  }
  const yawTo = (dx, dz) => Math.atan2(-dx, -dz);
  let tgtYaw = zs.length ? yawTo(zs[0].dx, zs[0].dz) : (Math.hypot(vx, vz) > 0.5 ? yawTo(vx, vz) : e.yaw);
  let dy = tgtYaw - e.yaw; while (dy > Math.PI) dy -= 2 * Math.PI; while (dy < -Math.PI) dy += 2 * Math.PI;
  const turn = pick(dy);
  // movement in the bot's frame after this turn
  let mv = 0;
  if (Math.hypot(vx, vz) > 0.15) {
    const ny = e.yaw + TURNS[turn], fx = -Math.sin(ny), fz = -Math.cos(ny), a = vx * fx + vz * fz, r = vx * -fz + vz * fx;
    const ang = Math.atan2(r, a);
    const opts = MOVES.map(([f, s], k) => ({k, ang: Math.atan2(s, f), z: f === 0 && s === 0})).filter((o) => !o.z);
    let best = 0, bd = 9; for (const o of opts) { let dd = Math.abs(ang - o.ang); if (dd > Math.PI) dd = 2 * Math.PI - dd; if (dd < bd) { bd = dd; best = o.k; } }
    mv = bd < 1.2 ? best : 2;
  }
  const charge = (A.t - A.lastSwing) * REPEAT;
  let use = 0;
  if (zs.length && zs[0].d < 3.0 && charge >= 12 && Math.abs(dy) < 0.6) use = 1;
  else if (zs.length && zs[0].d < 3.5) use = 6;
  return [mv, 0, turn, use];
}

async function pillarStep(i) {
  const A = arenas[i], b = bots[i], e = b.entity, P = A.pillar;
  if (!P || !e) return;
  if (e.position.y >= P.y0 + 1.05) {
    await rcon.send(`setblock ${P.x} ${P.y0} ${P.z} cobblestone keep`);
    A.blocks--; A.placed.push([P.x - cx(i), P.y0 - Y, P.z]); A.ev.push(['block']); b.swingArm(); A.pillar = null;
  } else if (A.t - P.t > 8) A.pillar = null;   // jump failed (e.g. ceiling, knocked back)
}

async function waitTicks(n) {
  const live = bots.filter((b) => b.entity && b.health > 0);
  await Promise.race([Promise.all(live.map((b) => new Promise((res) => {
    let c = 0; const done = () => { b.removeListener('physicsTick', h); b.removeListener('death', done); res(); };
    const h = () => { if (++c >= n) done(); }; b.on('physicsTick', h); b.once('death', done);
  }))), sleep(Math.max(400, 3 * n * 50 / (Number(process.env.MC_SPEED) || 1)))]);   // 2026-12-03: the cap must scale with the clock; at MC_SPEED 0.15 a fixed 400 ms cut steps short
}

async function init(k) {
  K = k;
  rcon = await Rcon.connect({host: '127.0.0.1', port: RCPORT, password: process.env.RCON_PASSWORD || 'botcamp'});
  for (const c of [`gamerule naturalRegeneration ${KIT === 'basic'}`, 'gamerule keepInventory true', 'gamerule doImmediateRespawn true', 'gamerule showDeathMessages false',
    'gamerule doDaylightCycle false', `time set ${process.env.Z_TIME || 'midnight'}`, `difficulty ${process.env.Z_DIFF || 'normal'}`, 'gamerule doMobSpawning false', 'gamerule doMobLoot false', 'gamerule spawnRadius 0',
    `tick rate ${20 * (Number(process.env.MC_SPEED) || 1)}`]) await rcon.send(c);
  for (let i = 0; i < K; i++) { await buildArena(i); arenas.push({}); }
  for (let n = 0; n < K; n++) {
    const b = mineflayer.createBot({host: '127.0.0.1', port: MCPORT, username: (process.env.Z_NAME && K === 1) ? process.env.Z_NAME : `${process.env.Z_PREFIX || 'za'}${n}`, version: '1.21.4', viewDistance: 'tiny'});
    b._died = false; b.on('death', () => { b._died = true; });
    b.on('error', (e) => log('bot err', n, e.message)); b.on('kicked', (r) => log('kicked', n, JSON.stringify(r).slice(0, 200)));
    b.on('entityHurt', (ent) => { if (ent.name === 'zombie' && arenas[n] && inArena(n, ent.position) && !arenas[n].waitReset) arenas[n].hitsNow = (arenas[n].hitsNow || 0) + 1; });
    b.on('entityDead', (ent) => { if (ent.name === 'zombie' && arenas[n] && inArena(n, ent.position) && !arenas[n].waitReset) arenas[n].killsNow = (arenas[n].killsNow || 0) + 1; });
    await new Promise((r) => { b.once('spawn', r); setTimeout(r, 8000); });
    bots.push(b);
    await rcon.send(`gamemode survival ${b.username}`);
  }
  await sleep(500);
  for (let i = 0; i < K; i++) await resetArena(i);
  if (SYNC) { await syncClock(); setInterval(syncClock, 1000); }
  await waitTicks(4);
}

function snap(i) {
  const A = arenas[i], b = bots[i], e = b.entity;
  return {a: e ? [+(e.position.x - cx(i)).toFixed(2), +(e.position.y - Y).toFixed(2), +e.position.z.toFixed(2), +e.yaw.toFixed(2), +b.health.toFixed(1), A.held, A.shield ? 1 : 0, A.draw >= 0 ? 1 : 0] : null,
    z: zombiesOf(i).map((z) => [z.id, +(z.position.x - cx(i)).toFixed(2), +(z.position.y - Y).toFixed(2), +z.position.z.toFixed(2), +z.yaw.toFixed(2)]),
    ev: A.ev, kills: A.kills, placed: A.placed.slice()};
}

// Clock sync (2026-12-03): the bots' physics (and so the env step) run on a client clock at MC_SPEED x real time, the world on
// the server's ticks. When the server falls behind (many zombies, 8 arenas, speed 10) the bots got up to ~2x more moves and
// actions per world tick than a real player: v5_fight (trained that way) clears 100 with the world at half speed and dies in
// ~15 s without it. Fix: once a second read the server's real tick time and slow the bots' clock to match (Z_SYNC=0 turns it off).
const BASE_SPEED = Number(process.env.MC_SPEED) || 1, SYNC = process.env.Z_SYNC !== '0';
let syncRatio = 1;
async function syncClock() {
  try {
    const q = await rcon.send('tick query'), m = q.match(/Average time per tick: ([\d.]+)ms \(Target: ([\d.]+)ms\)/);
    if (m) { syncRatio = Math.min(1, Number(m[2]) / Math.max(1e-3, Number(m[1]))); process.env.MC_SPEED = String(BASE_SPEED * syncRatio); }
  } catch (e) {}
}

async function step(acts) {
  for (let i = 0; i < K; i++) { arenas[i].ev = []; if (!arenas[i].waitReset) await apply(i, acts[i]); }
  await waitTicks(REPEAT);
  const rew = [], done = [], valid = [], recs = [];
  const info = {sync: syncRatio, eps: [], episodes: 0, hits: 0, kills: 0, deaths: 0, clears: 0, len: 0, shots: 0, blocks: 0, maxY: 0, uses: [0, 0, 0, 0, 0, 0, 0]};
  for (let i = 0; i < K; i++) {
    const A = arenas[i], b = bots[i];
    if (A.waitReset) { A.waitReset--; A.killsNow = 0; A.hitsNow = 0; rew.push(0); done.push(false); valid.push(false); if (RECORD) recs.push({wait: true}); continue; }
    await pillarStep(i);
    A.t++;
    if (A.t === 1 || (A.t % WAVE_EVERY === 0 && A.spawned < TOTAL) || (zombiesOf(i).length === 0 && A.spawned < TOTAL && A.t > 20)) await spawnWave(i);
    const died = b._died || b.health <= 0, hp = died ? 0 : b.health;
    const lost = Math.max(0, A.prevHp - hp); A.prevHp = hp;
    const kn = A.killsNow || 0; A.killsNow = 0; A.kills += kn;
    if (RECORD && process.env.Z_KILLFILE && (kn || A.t <= 1)) { try { fs.writeFileSync(process.env.Z_KILLFILE, String(A.kills)); } catch (e) {} }   // lets mc/cam.js switch shots on kill count (schedule entries with "k")
    const hn = A.hitsNow || 0; A.hitsNow = 0; A.hits += hn;
    const arrowHits = A.meleeStep ? 0 : hn;   // hurt events in a step without a melee hit are taken as arrow hits
    let r = kn + HIT_REW * arrowHits + A.meleeRew - 0.5 * lost / 20;   // v2c: spam-hitting paid +0.15 per tiny hit in v2
    if (REW_MODE === 'survive') r = SURV; else if (REW_MODE === 'fight') r += SURV;
    r -= TIMEPEN;
    A.meleeRew = 0; A.meleeStep = false;   // v2: +HIT_REW per zombie hurt (v1 had kills only: no kills were ever found)
    for (let k = 0; k < kn; k++) A.ev.push(['kill']);
    let end = false;
    if (died) { r -= 3; end = true; info.deaths++; }
    else if (A.kills >= TOTAL) { if (REW_MODE !== 'survive') r += 3; end = true; info.clears++; }
    else if (A.t >= MAX_STEPS) end = true;
    if (b.entity) info.maxY = Math.max(info.maxY, b.entity.position.y - Y);
    rew.push(r); done.push(end); valid.push(true);
    if (RECORD) recs.push(snap(i));
    if (end) {
      info.eps.push([A.kills, A.t, died ? 1 : 0, A.kills >= TOTAL ? 1 : 0, A.hits]);
      info.episodes++; info.kills += A.kills; info.hits += A.hits; info.len += A.t; info.shots += A.shots; info.blocks += A.placed.length;
      A.uses.forEach((u, k) => { info.uses[k] += u; });
      if (RECORD) recs[recs.length - 1].final = true;
      await resetArena(i);
    }
  }
  const obs = [];
  for (let i = 0; i < K; i++) obs.push(features(i));
  return {obs, rew, done, valid, info, rec: RECORD ? recs : undefined};
}

const rl = readline.createInterface({input: process.stdin});
rl.on('close', () => process.exit(0));
const queue = []; let busy = false;
rl.on('line', (l) => { queue.push(JSON.parse(l)); pump(); });
async function pump() {
  if (busy) return; busy = true;
  while (queue.length) {
    const m = queue.shift();
    try {
      if (m.cmd === 'init') { await init(m.k); const obs = []; for (let i = 0; i < K; i++) obs.push(features(i)); out({ok: true, obs, OBS}); }
      else if (m.cmd === 'step') out(await step(m.a));
      else if (m.cmd === 'quit') { for (const b of bots) b.quit(); await rcon.end(); process.exit(0); }
    } catch (e) { out({error: String(e && e.stack || e)}); }
  }
  busy = false;
}
