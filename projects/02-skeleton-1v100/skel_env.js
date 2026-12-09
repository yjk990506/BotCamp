// 1 AI vs 100 skeletons: the Minecraft environment for RL. Python talks to this over stdin/stdout (one JSON per line).
// It started as a copy of ../01-zombie-1v100/zombie_env.js, so the zombie options (waves, bow, blocks, pillars, the older
// rewards) are still here. The skeleton game is Z_KIT=sword with Z_REW=skel2.
// K arenas side by side (25x25 inside, barrier walls), one bot per arena. All skeletons get a bow and are summoned at the
// first step. A skeleton hit by another skeleton's arrow fights back: that is plain Minecraft, nothing here changes it.
// Kits: 'sword' = iron sword + shield, 'shield' = shield only (no natural regeneration with either), 'basic' and 'full' are
// the zombie kits. One step = REPEAT physics ticks (0.1 s of game time). Actions: [move 0-6, jump 0-1, turn 0-4, use].
// With the sword kit a hit only lands on the skeleton under the crosshair within 3 blocks (no aim assist).
// Zombie kits only: use 0-6 = none, melee hit, hold sword, hold axe, bow, place a block under yourself, raise shield; the bow
// is pitched toward the zombie nearest the crosshair and blocks are placed with /setblock.
const mineflayer = require('mineflayer');
const {Rcon} = require('rcon-client');
const readline = require('readline');
const fs = require('fs');

const REPEAT = 2, HALF = 12, GAP = 60, X0 = 3000, Y = -60;
const TOTAL = Number(process.env.Z_TOTAL || 100), MAX_STEPS = Number(process.env.Z_STEPS || 1200), WAVE_EVERY = Number(process.env.Z_WAVE || 100);
const HIT_REW = Number(process.env.Z_HIT || 0.15), MELEE_REW = Number(process.env.Z_MELEE || 0.3);   // zombie rewards: per hurt zombie, melee scaled by charge
// Z_KIT=basic: iron sword + shield only, no armor, no strength; natural regeneration on and never hungry (the normal game for a
// fed player). Z_SCRIPT=1: a hand-written policy replaces the actions (a quick sanity check, not RL).
const KIT = process.env.Z_KIT || 'full', SCRIPT = !!process.env.Z_SCRIPT;
// Z_REW: 'survive' = +SURV per step alive, -3 on death (nothing for kills); 'fight' = survive + the combat reward
// (+1 per kill, melee reward scaled by attack charge, -0.5 x damage/20, +3 for clearing all); 'v3' (default) = combat reward only. Skeleton rewards are in step().
// Z_TIMEPEN = cost per step. Per-episode results go out in info.eps.
const REW_MODE = process.env.Z_REW || 'v3', SURV = Number(process.env.Z_SURV || 0.01), TIMEPEN = Number(process.env.Z_TIMEPEN || 0);
const ALIVE_CAP = 100, ARROWS = 32, BLOCKS = 24, KZ = 8;
const MOVES = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1]];
const TURNS = [-0.5, -0.17, 0, 0.17, 0.5];
const KA = 6, CHARGE_OBS = process.env.Z_CHARGE_OBS === '1', OBS = 18 + KZ * 5 + 2 + KA * 6 + 1 + (CHARGE_OBS ? 1 : 0);   // Z_CHARGE_OBS=1 adds the sword charge
// Z_CURR=1 (start-state curriculum, off by default): Python sends the level each arena uses at its next reset ('lv' in init/step).
// Level = [skeletons, skeleton health, placement, step cap, min dist, max dist, max angle off the bot's facing (rad)]. 'bot' = one skeleton
// placed relative to the bot, 'ring' = the normal two rings (radius 9 and 11). Levels 1-3 sit between a weak skeleton in
// front and a full one 5-7 blocks away; without them no arena ever passed that jump. The last level is the real game (100, 6000 steps).
const CURR = process.env.Z_CURR === '1', BLOCK_CAP = Number(process.env.Z_BLOCK_CAP || 20);   // kite: only the first BLOCK_CAP shield blocks per episode pay, so blocking alone can't farm reward
const LEVELS = [[1, 2, 'bot', 200, 2.5, 2.5, 0], [1, 6, 'bot', 200, 2.5, 2.5, 0], [1, 10, 'bot', 250, 3, 4, 0.5], [1, 20, 'bot', 300, 3, 3.5, 0.5],
  [1, 20, 'bot', 300, 5, 7, Math.PI], [3, 20, 'ring', 600], [10, 20, 'ring', 1200], [30, 20, 'ring', 3000], [100, 20, 'ring', 6000]];
const MCPORT = Number(process.env.MC_PORT || 25565), RCPORT = Number(process.env.RCON_PORT || 25575), RECORD = !!process.env.Z_RECORD;
const SPAWN_FIX = process.env.Z_SPAWN_FIX === '1';   // see spawnWave; also waits 14 instead of 4 steps after a reset so the obs has no dying skeletons
const EVLOG = process.env.Z_EVLOG === '1';   // per-step event columns: [ownKills, allKills, arrowHits(as in 'skel'), selfHurtEvents, hpLost, died, cleared, swordHits, t, hp]
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
const log = (...a) => process.stderr.write(a.join(' ') + '\n');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let rcon, K = 0, bots = [], arenas = [];
const ARENA0 = Number(process.env.Z_ARENA0 || 0);   // first arena slot of this worker (several workers share one server)
const cx = (i) => X0 + (i + ARENA0) * GAP;
const inArena = (i, p) => Math.abs(p.x - cx(i)) <= HALF + 1 && Math.abs(p.z) <= HALF + 1 && p.y > Y - 3 && p.y < Y + 20;
const zombiesOf = (i) => Object.values(bots[i].entities).filter((e) => e.name === 'skeleton' && e.isValid !== false && inArena(i, e.position));

async function buildArena(i) {
  const x = cx(i), H = HALF + 1;
  await rcon.send(`forceload add ${x - 32} -32 ${x + 32} 32`); await sleep(150);
  await rcon.send(`fill ${x - H} ${Y} -${H} ${x + H} ${Y + 14} ${H} air`);
  await rcon.send(`fill ${x - H} ${Y - 1} -${H} ${x + H} ${Y - 1} ${H} smooth_stone`);
  for (const [a, b] of [[`${x - H} ${Y} -${H}`, `${x + H} ${Y + 14} -${H}`], [`${x - H} ${Y} ${H}`, `${x + H} ${Y + 14} ${H}`],
    [`${x - H} ${Y} -${H}`, `${x - H} ${Y + 14} ${H}`], [`${x + H} ${Y} -${H}`, `${x + H} ${Y + 14} ${H}`]]) await rcon.send(`fill ${a} ${b} barrier`);
  for (const [px, pz] of PILLARS) await rcon.send(`fill ${x + px} ${Y} ${pz} ${x + px + 1} ${Y + 3} ${pz + 1} stone_bricks`);
  if (process.env.Z_PRETTY) await decorate(x, H);   // looks only, for filming: full blocks swapped for full blocks, same collisions
}

// Z_PRETTY: filming set, Z_THEME = colosseum | desert | nether. Inside the arena only full, normal-friction, harmless blocks
// replace full blocks (floor at Y-1, the wall columns that are already barrier), so the bot and skeletons move exactly as in training.
// Every prop stays outside the walls. Built once at init.
async function decorate(x, H) {
  const T = process.env.Z_THEME || 'desert';
  const rnd = (a, b, k) => { const v = Math.sin(a * 12.9898 + b * 78.233 + k * 37.719) * 43758.5453; return v - Math.floor(v); };
  const pick = (arr, a, b, k) => arr[Math.floor(rnd(a, b, k) * arr.length)];
  const S = {
    colosseum: {ground: 'coarse_dirt', floor: 'polished_andesite', ring: 'polished_deepslate', mid: 'chiseled_stone_bricks', wall: ['stone_bricks', 'stone_bricks', 'stone_bricks', 'cracked_stone_bricks', 'mossy_stone_bricks'], cap: 'chiseled_stone_bricks', seat: 'stone_bricks', seatTop: 'smooth_stone', outer: 'deepslate_bricks', light: 'soul_lantern', post: 'polished_blackstone_brick_wall'},
    desert: {ground: 'sand', floor: 'smooth_sandstone', ring: 'cut_sandstone', mid: 'chiseled_sandstone', wall: ['cut_sandstone', 'cut_sandstone', 'sandstone', 'smooth_sandstone'], cap: 'chiseled_sandstone', seat: 'sandstone', seatTop: 'smooth_sandstone', outer: 'cut_sandstone', light: 'lantern', post: 'sandstone_wall'},
    nether: {ground: 'netherrack', floor: 'polished_blackstone_bricks', ring: 'blackstone', mid: 'gilded_blackstone', wall: ['red_nether_bricks', 'red_nether_bricks', 'nether_bricks', 'cracked_nether_bricks'], cap: 'chiseled_nether_bricks', seat: 'nether_bricks', seatTop: 'polished_blackstone', outer: 'red_nether_bricks', light: 'lantern', post: 'nether_brick_fence'},
  }[T];
  // several arenas side by side (GAP apart): every change stays inside this arena's own strip |dx| <= GAP/2 - 1 (otherwise one
  // arena's set overwrites the neighbours' barrier walls)
  const XR = (K > 1 || ARENA0 > 0) ? GAP / 2 - 1 : 96, cl = (v) => Math.max(-XR, Math.min(XR, v));
  for (const [a0, a1] of [[cl(-96), -1], [0, cl(96)]]) for (const [b0, b1] of [[-96, -1], [0, 96]]) {   // ground to the horizon (fill limit: 4 pieces)
    await rcon.send(`fill ${x + a0} ${Y - 1} ${b0} ${x + a1} ${Y - 1} ${b1} ${S.ground}`); await rcon.send(`fill ${x + a0} ${Y} ${b0} ${x + a1} ${Y} ${b1} air replace short_grass`); }
  for (let dx = cl(-64); dx <= cl(64); dx++) {   // clear earlier sets OUTSIDE the arena only (the barrier walls and the arena air stay untouched)
    if (Math.abs(dx) > H) await rcon.send(`fill ${x + dx} ${Y} -64 ${x + dx} ${Y + 20} 64 air`);
    else { await rcon.send(`fill ${x + dx} ${Y} -64 ${x + dx} ${Y + 20} ${-H - 1} air`); await rcon.send(`fill ${x + dx} ${Y} ${H + 1} ${x + dx} ${Y + 20} 64 air`); }
  }
  // floor: plain tiles, a 2-wide border ring, a cross-shaped emblem in the middle (regular, not noisy)
  await rcon.send(`fill ${x - H + 1} ${Y - 1} ${-H + 1} ${x + H - 1} ${Y - 1} ${H - 1} ${S.ring}`);
  await rcon.send(`fill ${x - H + 3} ${Y - 1} ${-H + 3} ${x + H - 3} ${Y - 1} ${H - 3} ${S.floor}`);
  await rcon.send(`fill ${x - 3} ${Y - 1} -1 ${x + 3} ${Y - 1} 1 ${S.mid}`); await rcon.send(`fill ${x - 1} ${Y - 1} -3 ${x + 1} ${Y - 1} 3 ${S.mid}`);
  // arena wall: 4 blocks of the theme's bricks in the barrier columns, carved caps every 3rd block
  for (let k = -H; k <= H; k++) for (const [wx, wz] of [[k, -H], [k, H], [-H, k], [H, k]]) {
    for (let y = 0; y < 4; y++) await rcon.send(`setblock ${x + wx} ${Y + y} ${wz} ${pick(S.wall, wx, wz, 10 + y)}`);
    if (k % 3 === 0) await rcon.send(`setblock ${x + wx} ${Y + 4} ${wz} ${S.cap}`);
  }
  // stands rising outward (6 rows), an outer wall with lights on posts
  for (let d = 1; d <= 6; d++) { const r = H + d, y = Y + 1 + d;
    await rcon.send(`fill ${x - r} ${Y} ${-r} ${x + r} ${y - 1} ${-r} ${S.seat}`); await rcon.send(`fill ${x - r} ${Y} ${r} ${x + r} ${y - 1} ${r} ${S.seat}`);
    await rcon.send(`fill ${x - r} ${Y} ${-r} ${x - r} ${y - 1} ${r} ${S.seat}`); await rcon.send(`fill ${x + r} ${Y} ${-r} ${x + r} ${y - 1} ${r} ${S.seat}`);
    await rcon.send(`fill ${x - r} ${y} ${-r} ${x + r} ${y} ${-r} ${S.seatTop}`); await rcon.send(`fill ${x - r} ${y} ${r} ${x + r} ${y} ${r} ${S.seatTop}`);
    await rcon.send(`fill ${x - r} ${y} ${-r} ${x - r} ${y} ${r} ${S.seatTop}`); await rcon.send(`fill ${x + r} ${y} ${-r} ${x + r} ${y} ${r} ${S.seatTop}`); }
  const O = H + 7;
  for (const [a, b] of [[`${x - O} ${Y} ${-O}`, `${x + O} ${Y + 10} ${-O}`], [`${x - O} ${Y} ${O}`, `${x + O} ${Y + 10} ${O}`], [`${x - O} ${Y} ${-O}`, `${x - O} ${Y + 10} ${O}`], [`${x + O} ${Y} ${-O}`, `${x + O} ${Y + 10} ${O}`]])
    await rcon.send(`fill ${a} ${b} ${S.outer}`);
  for (let k = -O + 3; k <= O - 3; k += 5) for (const [px, pz] of [[k, -O], [k, O], [-O, k], [O, k]]) {
    await rcon.send(`setblock ${x + px} ${Y + 11} ${pz} ${S.post}`); await rcon.send(`setblock ${x + px} ${Y + 12} ${pz} ${S.light}`); }
  // outside props by theme (all beyond the outer wall)
  for (let dx = cl(-60); dx <= cl(60); dx++) for (let dz = -60; dz <= 60; dz++) {
    const d = Math.max(Math.abs(dx), Math.abs(dz)); if (d <= O + 2) continue; const q = rnd(dx, dz, 4);
    if (T === 'colosseum') {
      if (q < 0.012) await rcon.send(`setblock ${x + dx} ${Y} ${dz} dead_bush`);
      else if (q < 0.016) { const h = 2 + Math.floor(rnd(dx, dz, 5) * 4); await rcon.send(`fill ${x + dx} ${Y} ${dz} ${x + dx} ${Y + h} ${dz} ${pick(['stone_bricks', 'cracked_stone_bricks', 'mossy_stone_bricks'], dx, dz, 6)}`); }   // broken columns
      else if (q < 0.019) await rcon.send(`setblock ${x + dx} ${Y} ${dz} bone_block[axis=x]`);
    } else if (T === 'desert') {
      if (q < 0.012) await rcon.send(`setblock ${x + dx} ${Y} ${dz} dead_bush`);
      else if (q < 0.016) { const h = 2 + Math.floor(rnd(dx, dz, 5) * 5); await rcon.send(`fill ${x + dx} ${Y} ${dz} ${x + dx} ${Y + h} ${dz} ${pick(['sandstone', 'cut_sandstone', 'chiseled_sandstone'], dx, dz, 6)}`); }
      else if (q < 0.019) await rcon.send(`setblock ${x + dx} ${Y} ${dz} bone_block[axis=z]`);
      else if (q < 0.020 && d > 40) await rcon.send(`fill ${x + dx} ${Y} ${dz} ${x + dx} ${Y + 2} ${dz} cactus`);
    } else {
      if (q < 0.02) await rcon.send(`setblock ${x + dx} ${Y - 1} ${dz} ${pick(['crimson_nylium', 'soul_soil', 'magma_block', 'blackstone'], dx, dz, 7)}`);
      else if (q < 0.024) { const h = 2 + Math.floor(rnd(dx, dz, 5) * 5); await rcon.send(`fill ${x + dx} ${Y} ${dz} ${x + dx} ${Y + h} ${dz} ${pick(['basalt', 'blackstone', 'nether_bricks'], dx, dz, 6)}`); }
      else if (q < 0.026) await rcon.send(`setblock ${x + dx} ${Y} ${dz} shroomlight`);
      else if (q < 0.0275 && d > 30) await rcon.send(`setblock ${x + dx} ${Y - 1} ${dz} lava`);   // single sunk lava cells: cannot flow out (ground level)
    }
  }
}
const PILLARS = [[-6, -6], [5, -6], [-6, 5], [5, 5], [-1, -1]].slice(0, Number(process.env.Z_PILLARS || 0));   // off by default: the skeleton arena has no cover
const RING = process.env.Z_RING !== '0';
const box = (i) => `x=${cx(i) - HALF - 1},y=${Y - 2},z=${-HALF - 1},dx=${2 * HALF + 2},dy=24,dz=${2 * HALF + 2}`;

async function resetArena(i) {
  const A = arenas[i], b = bots[i], x = cx(i);
  await rcon.send(`kill @e[type=!player,tag=!cam,${box(i)}]`);
  await rcon.send(`fill ${x - HALF} ${Y} -${HALF} ${x + HALF} ${Y + 13} ${HALF} air replace cobblestone`);
  if (b.health <= 0) { const back = new Promise((r) => { b.once('spawn', r); setTimeout(r, 3000); }); try { b.respawn(); } catch (e) {} await back; await sleep(30); }
  const n = b.username;
  await rcon.send(`clear ${n}`);
  const kit = KIT === 'shield' || KIT === 'sword' ? [...(KIT === 'sword' ? [`item replace entity ${n} hotbar.0 with minecraft:iron_sword[unbreakable={}]`] : []), `item replace entity ${n} weapon.offhand with minecraft:shield[unbreakable={}]`,
    `tp ${n} ${x} ${Y} 0 ${(Math.random() * 360 - 180).toFixed(0)} 0`, `effect give ${n} minecraft:instant_health 1 10 true`, `effect give ${n} minecraft:saturation infinite 0 true`] : KIT === 'basic' ? [`item replace entity ${n} hotbar.0 with minecraft:iron_sword[unbreakable={}]`, `item replace entity ${n} weapon.offhand with minecraft:shield[unbreakable={}]`,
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
  const L = CURR ? LEVELS[Math.max(0, Math.min(LEVELS.length - 1, A.nextLevel ?? LEVELS.length - 1))] : null;
  A.level = CURR ? LEVELS.indexOf(L) : -1; A.total = L ? L[0] : TOTAL; A.skHp = L ? L[1] : 20; A.place = L ? L[2] : 'ring'; A.maxSteps = L ? L[3] : MAX_STEPS; A.lvGeo = L ? L.slice(4) : null;
  A.yaw0 = b.entity ? b.entity.yaw : 0;
  Object.assign(A, {t: 0, spawned: 0, wave: 0, kills: 0, botKills: 0, botKillsNow: 0, botHit: {}, swingAt: {}, swordHits: 0, swordHitsNow: 0, fullHitsNow: 0, fullHits: 0, prevHp: 20, held: 0, draw: -1, shield: false, arrows: ARROWS, blocks: BLOCKS, pillar: null,
    waitReset: SPAWN_FIX ? 14 : 4, hits: 0, blocked: 0, blocksNow: 0, lastSwing: -99, meleeRew: 0, meleeStep: false, ev: [], placed: [], uses: [0, 0, 0, 0, 0, 0, 0], shots: 0, known: new Set()});
}

async function spawnWave(i) {
  const A = arenas[i], b = bots[i], x = cx(i);
  // Z_SPAWN_FIX=1: the first wave ignores the bot's entity list. Without it, skeletons /kill-ed at the reset are
  // still in their 1 s death animation at step 1, are counted as alive, and only 100 minus that many are summoned (anything from 0 to 100).
  // Training and filming for the video both used Z_SPAWN_FIX=1.
  const TOT = A.total ?? TOTAL;
  const n = (SPAWN_FIX && A.t === 1) ? TOT - A.spawned : Math.min(TOT - A.spawned, ALIVE_CAP - zombiesOf(i).length);
  A.wave++;
  for (let k = 0; k < n; k++) {
    let px, pz;
    if (A.place === 'bot') {   // curriculum: one skeleton placed relative to the bot (distance and angle off its facing from the level)
      const [dmin, dmax, ang] = A.lvGeo, e = b.entity, yaw = e ? e.yaw + (Math.random() * 2 - 1) * ang : 0, d = dmin + (dmax - dmin) * Math.random();
      const bx = e ? e.position.x : x, bz = e ? e.position.z : 0;
      px = Math.max(x - HALF + 1.5, Math.min(x + HALF - 1.5, bx - Math.sin(yaw) * d)); pz = Math.max(-HALF + 1.5, Math.min(HALF - 1.5, bz - Math.cos(yaw) * d));
    } else if (RING) {   // two rings around the arena centre (radius 9 and 11, half each), evenly spaced, random turn per episode
      if (k === 0) A.ringRot = Math.random() * 2 * Math.PI;
      const half = Math.ceil(n / 2), inner = k < half, m = inner ? half : n - half, j = inner ? k : k - half, rad = inner ? 9 : 11;
      const a = A.ringRot + 2 * Math.PI * (j + (inner ? 0 : 0.5)) / m;
      px = x + rad * Math.cos(a); pz = rad * Math.sin(a);
    } else
    for (let tries = 0; tries < 20; tries++) {   // on the edge, at least 8 blocks from the bot
      const side = Math.floor(Math.random() * 4), u = (Math.random() * 2 - 1) * (HALF - 1);
      [px, pz] = side === 0 ? [x - HALF + 1, u] : side === 1 ? [x + HALF - 1, u] : side === 2 ? [x + u, -HALF + 1] : [x + u, HALF - 1];
      if (!b.entity || Math.hypot(px - b.entity.position.x, pz - b.entity.position.z) > 8) break;
    }
    await rcon.send(`summon skeleton ${px.toFixed(1)} ${Y} ${pz.toFixed(1)} {PersistenceRequired:1b,CanPickUpLoot:0b,HandItems:[{id:"minecraft:bow",count:1},{}],ArmorItems:[{},{},{},{id:"minecraft:leather_helmet",count:1,components:{"minecraft:unbreakable":{}}}]${(A.skHp ?? 20) < 20 ? `,Health:${A.skHp}f` : ''}}`);   // unbreakable cap: no burning in daylight, so games can run at noon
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
    A.draw >= 0 ? Math.min(1, (A.t - A.draw) / 10) : 0, A.arrows / ARROWS, A.blocks / BLOCKS, A.shield ? 1 : 0, 1 - A.t / (A.maxSteps ?? MAX_STEPS), A.kills / (A.total ?? TOTAL), pa / HALF, pr / HALF, A.wave / 10];
  const zs = zombiesOf(i).map((z) => { const dx = z.position.x - e.position.x, dz = z.position.z - e.position.z; return {z, dx, dz, dy: z.position.y - e.position.y, d: Math.hypot(dx, dz)}; }).sort((p, q) => p.d - q.d);
  for (let k = 0; k < KZ; k++) {
    const q = zs[k]; if (!q) { f.push(0, 0, 0, 0, 0); continue; }
    const [a, r] = local(b, q.dx, q.dz); f.push(a / 16, r / 16, q.d / 16, q.dy / 4, 1);
  }
  f.push(zs.length / ALIVE_CAP, A.spawned / (A.total ?? TOTAL));
  // flying arrows (not stuck: moving), nearest first: local position, height, local velocity, present
  const ar = Object.values(b.entities).filter((q) => q.name === 'arrow' && q.velocity && Math.hypot(q.velocity.x, q.velocity.y, q.velocity.z) > 0.05 && inArena(i, q.position))
    .map((q) => ({q, dx: q.position.x - e.position.x, dz: q.position.z - e.position.z, d: q.position.distanceTo(e.position)})).sort((p, q) => p.d - q.d);
  for (let k = 0; k < KA; k++) {
    const a = ar[k]; if (!a) { f.push(0, 0, 0, 0, 0, 0); continue; }
    const [la, lr] = local(b, a.dx, a.dz), [va2, vr2] = local(b, a.q.velocity.x, a.q.velocity.z);
    f.push(la / 16, lr / 16, (a.q.position.y - e.position.y) / 4, va2, vr2, 1);
  }
  f.push(Math.min(1, ar.length / 20));
  if (CHARGE_OBS) f.push(Math.min(1, ((A.t - A.lastSwing) * REPEAT + 0.5) / (A.held === 1 ? 20 : 12.5)));   // same charge formula as apply()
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
    const z = (KIT === 'sword') ? (() => { const t = b.entityAtCursor(3); return t && t.name === 'skeleton' ? t : null; })() : crosshairTarget(i, 3.2, 0.5);   // sword kit: no aim assist, only what is under the crosshair within 3 blocks
    const cd = A.held === 1 ? 20 : 12.5, c = Math.min(1, ((A.t - A.lastSwing) * REPEAT + 0.5) / cd);   // attack charge, ticks
    A.lastSwing = A.t;
    if (z) { b.attack(z); (A.botHit = A.botHit || {})[z.id] = A.t; (A.swingAt = A.swingAt || {})[z.id] = A.t; (A.swingC = A.swingC || {})[z.id] = c; A.meleeRew += MELEE_REW * (0.2 + 0.8 * c * c) ** 2; A.meleeStep = true; } else b.swingArm();
    A.ev.push(['swing']);
  }
  // bow: one press starts a full draw; it keeps drawing on its own and releases after 10 steps (moving/turning still allowed);
  // while drawing, the other uses are ignored (letting them cancel the draw made shots almost impossible to finish)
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

// hand-written policy for Z_SCRIPT (zombie game): face the nearest zombie, hit when the sword is charged, shield up in between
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
  }))), sleep(Math.max(400, 3 * n * 50 / (Number(process.env.MC_SPEED) || 1)))]);   // the cap must scale with the clock: at MC_SPEED 0.15 a fixed 400 ms cut steps short
}

async function init(k) {
  K = k;
  rcon = await Rcon.connect({host: '127.0.0.1', port: RCPORT, password: process.env.RCON_PASSWORD || 'botcamp'});
  for (const c of [`gamerule naturalRegeneration ${KIT === 'basic'}`, 'gamerule keepInventory true', 'gamerule doImmediateRespawn true', 'gamerule showDeathMessages false',
    'gamerule doDaylightCycle false', `time set ${process.env.Z_TIME || 'noon'}`, `difficulty ${process.env.Z_DIFF || 'normal'}`, 'gamerule doMobSpawning false', 'gamerule doMobLoot false', 'gamerule spawnRadius 0',
    `tick rate ${20 * (Number(process.env.MC_SPEED) || 1)}`]) await rcon.send(c);
  for (let i = 0; i < K; i++) { await buildArena(i); arenas.push({nextLevel: (globalThis.pendingLv || [])[i]}); }
  for (let n = 0; n < K; n++) {
    const b = mineflayer.createBot({host: '127.0.0.1', port: MCPORT, username: process.env.Z_NAMES ? process.env.Z_NAMES.split(',')[n] : (process.env.Z_NAME && K === 1) ? process.env.Z_NAME : `${process.env.Z_PREFIX || 'sk'}${n}`, version: '1.21.4', viewDistance: 'tiny'});
    b._died = false; b.on('death', () => { b._died = true; });
    b.on('error', (e) => log('bot err', n, e.message)); b.on('kicked', (r) => log('kicked', n, JSON.stringify(r).slice(0, 200)));
    b.on('entityHurt', (ent) => { if (ent === b.entity && arenas[n]) arenas[n].selfHurt = (arenas[n].selfHurt || 0) + 1; });
    // shield block: the server sends entity status 29 to the blocking player, health unchanged
    b._client.on('entity_status', (p) => { if (b.entity && p.entityId === b.entity.id && p.entityStatus === 29 && arenas[n] && !arenas[n].waitReset) { arenas[n].blocksNow = (arenas[n].blocksNow || 0) + 1; if (RECORD && arenas[n].ev) arenas[n].ev.push(['blk']); } });
    // recording only: every arrow launched in the arena and where it started (used to place sounds in the video)
    b.on('entitySpawn', (ent) => { if (RECORD && ent.name === 'arrow' && arenas[n] && inArena(n, ent.position) && !arenas[n].waitReset && arenas[n].ev)
      arenas[n].ev.push(['arrow', +(ent.position.x - cx(n)).toFixed(2), +(ent.position.y - Y).toFixed(2), +ent.position.z.toFixed(2)]); });
    b.on('entityHurt', (ent) => { if (ent.name === 'skeleton' && arenas[n] && inArena(n, ent.position) && !arenas[n].waitReset) { const A = arenas[n]; A.hitsNow = (A.hitsNow || 0) + 1;
      if (RECORD && A.ev) A.ev.push(['hurt', ent.id, +(ent.position.x - cx(n)).toFixed(2), +ent.position.z.toFixed(2)]);
      // confirmed sword hit: the server reports this skeleton hurt within 1 step of the bot's attack on it (counted once per attack)
      if (A.swingAt && A.swingAt[ent.id] !== undefined && A.t - A.swingAt[ent.id] <= 1) { delete A.swingAt[ent.id]; A.swordHitsNow = (A.swordHitsNow || 0) + 1; if ((A.swingC || {})[ent.id] >= 0.9) A.fullHitsNow = (A.fullHitsNow || 0) + 1; } } });
    b.on('entityDead', (ent) => { if (ent.name === 'skeleton' && arenas[n] && inArena(n, ent.position) && !arenas[n].waitReset) { const A = arenas[n]; A.killsNow = (A.killsNow || 0) + 1;
      // bot kill = the bot's sword hit this skeleton within the last 5 s (100 ticks, the same window Minecraft uses to credit a player kill); otherwise a team kill
      const own = A.botHit && A.botHit[ent.id] !== undefined && A.t - A.botHit[ent.id] <= 50; if (own) A.botKillsNow = (A.botKillsNow || 0) + 1;
      if (RECORD && A.ev) A.ev.push(['dead', ent.id, own ? 1 : 0, +(ent.position.x - cx(n)).toFixed(2), +ent.position.z.toFixed(2)]); } });   // recording only: who died where, own kill or not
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
    ev: A.ev.splice(0), kills: A.kills, placed: A.placed.slice()};
}

// Clock sync: the bots' physics (and so the env step) run on a client clock at MC_SPEED x real time, the world on
// the server's ticks. When the server falls behind (many zombies, 8 arenas, speed 10) the bots got up to ~2x more moves and
// actions per world tick than a real player, and a policy trained like that falls apart at normal speed (see project 01).
// Fix: once a second read the server's real tick time and slow the bots' clock to match (Z_SYNC=0 turns it off).
const BASE_SPEED = Number(process.env.MC_SPEED) || 1, SYNC = process.env.Z_SYNC !== '0';
let syncRatio = 1;
async function syncClock() {
  try {
    const q = await rcon.send('tick query'), m = q.match(/Average time per tick: ([\d.]+)ms \(Target: ([\d.]+)ms\)/);
    if (m) { syncRatio = Math.min(1, Number(m[2]) / Math.max(1e-3, Number(m[1]))); process.env.MC_SPEED = String(BASE_SPEED * syncRatio); }
  } catch (e) {}
}

async function step(acts) {
  for (let i = 0; i < K; i++) { if (!RECORD) arenas[i].ev = []; if (!arenas[i].waitReset) await apply(i, acts[i]); }   // RECORD: ev is emptied by snap() instead, so events that land between steps are not lost
  await waitTicks(REPEAT);
  const rew = [], done = [], valid = [], recs = [], evlog = [];
  const info = {sync: syncRatio, eps: [], episodes: 0, hits: 0, kills: 0, deaths: 0, clears: 0, len: 0, shots: 0, blocks: 0, maxY: 0, uses: [0, 0, 0, 0, 0, 0, 0]};
  for (let i = 0; i < K; i++) {
    const A = arenas[i], b = bots[i];
    if (A.waitReset) { A.waitReset--; A.killsNow = 0; A.hitsNow = 0; rew.push(0); done.push(false); valid.push(false); if (RECORD) recs.push({wait: true}); if (EVLOG) evlog.push(null); continue; }
    await pillarStep(i);
    A.t++;
    if (A.t === 1 || (A.t % WAVE_EVERY === 0 && A.spawned < TOTAL) || (zombiesOf(i).length === 0 && A.spawned < (A.total ?? TOTAL) && A.t > 20)) await spawnWave(i);
    const died = b._died || b.health <= 0, hp = died ? 0 : b.health;
    const lost = Math.max(0, A.prevHp - hp); A.prevHp = hp;
    const kn = A.killsNow || 0; A.killsNow = 0; A.kills += kn;
    const bk = A.botKillsNow || 0; A.botKillsNow = 0; A.botKills = (A.botKills || 0) + bk;
    const sw = A.swordHitsNow || 0; A.swordHitsNow = 0; A.swordHits = (A.swordHits || 0) + sw;
    if (RECORD && process.env.Z_KILLFILE && (kn || A.t <= 1)) { try { fs.writeFileSync(process.env.Z_KILLFILE, String(A.kills)); } catch (e) {} }   // lets the camera script switch shots on kill count (schedule entries with "k")
    const hn = A.hitsNow || 0; A.hitsNow = 0; A.hits += hn;
    const arrowHits = A.meleeStep ? 0 : hn;   // hurt events in a step without a melee hit are taken as arrow hits
    let r = kn + HIT_REW * arrowHits + A.meleeRew - 0.5 * lost / 20;   // zombie combat reward
    const sh = A.selfHurt || 0; A.selfHurt = 0;
    const blk = A.blocksNow || 0; A.blocksNow = 0; A.blocked = (A.blocked || 0) + blk;
    const TOT = A.total ?? TOTAL, cleared = !died && A.kills >= TOT, timeout = !died && !cleared && A.t >= (A.maxSteps ?? MAX_STEPS);
    if (REW_MODE === 'survive') r = SURV; else if (REW_MODE === 'fight') r += SURV;
    else if (REW_MODE === 'skel') r = (died ? 0 : SURV) - (lost > 0 ? 0.1 * Math.max(1, sh) : 0) + (process.env.Z_TEAMKILL_REW === '1' ? kn : bk);   // +SURV alive, -0.1 per arrow that took health (shield blocks take none), +1 per own kill (team kills too with Z_TEAMKILL_REW=1)
    else if (REW_MODE === 'skelhit') r = bk + 0.1 * sw;   // +1 per own kill, +0.1 per confirmed sword hit; no survival, arrow or death terms
    else if (REW_MODE === 'skel2') r = (died ? 0 : 0.001) - (lost > 0 ? 1 * Math.max(1, sh) : 0) + bk - (died ? 10 : 0) + (!died && A.kills >= TOTAL ? 10 : 0);   // used for the video: +0.001 alive, -1 per arrow that took health, -10 death, +1 own kill, +10 all dead
    else if (REW_MODE === 'kite') r = bk + 0.1 * sw + 0.1 * Math.max(0, Math.min(blk, BLOCK_CAP - (A.blocked - blk))) - (lost > 0 ? 0.2 * Math.max(1, sh) : 0) - (died || timeout ? 5 : 0) + (cleared ? 5 : 0);   // kiting: own kill +1, sword hit +0.1, shield block +0.1, -0.2 per arrow that took health, death or time-out -5, clear +5, no survival term
    // kite2 (no cap): shield block +0.1, block-then-strike +1.0 (a confirmed sword hit within 20 steps = 2 s after a block;
    // each sword hit pays for at most one block, each block at most once), own kill +1, sword hit +0.3, -0.2 per arrow that took health,
    // death -2, time-out -5, clear +5, no survival term
    const swf = A.fullHitsNow || 0; A.fullHitsNow = 0; A.fullHits = (A.fullHits || 0) + swf;   // confirmed sword hits made at >= 90% attack charge
    if (A.t === 1) A.blkT = [];
    for (let k = 0; k < blk; k++) A.blkT.push(A.t);
    A.blkT = A.blkT.filter((t0) => A.t - t0 <= 20);
    const combo = Math.min(REW_MODE === 'kite3' ? swf : sw, A.blkT.length); A.blkT.splice(0, combo); A.combos = (A.t === 1 ? 0 : (A.combos || 0)) + combo;
    // kite3: own kill +3, sword hit +0.3 only at >= 90% charge, combo = block then a full-charge hit within 2 s
    if (REW_MODE === 'kite3') r = 3 * bk + 0.3 * swf + 0.1 * blk + 1.0 * combo - (lost > 0 ? 0.2 * Math.max(1, sh) : 0) - (died ? 2 : 0) - (timeout ? 5 : 0) + (cleared ? 5 : 0);
    if (REW_MODE === 'kite2') r = bk + 0.3 * sw + 0.1 * blk + 1.0 * combo - (lost > 0 ? 0.2 * Math.max(1, sh) : 0) - (died ? 2 : 0) - (timeout ? 5 : 0) + (cleared ? 5 : 0);
    r -= TIMEPEN;
    A.meleeRew = 0; A.meleeStep = false;
    for (let k = 0; k < kn; k++) A.ev.push(['kill']);
    let end = false;
    if (died) { r -= REW_MODE === 'skel' ? 5 : (REW_MODE === 'skelhit' || REW_MODE === 'skel2' || REW_MODE === 'kite' || REW_MODE === 'kite2' || REW_MODE === 'kite3') ? 0 : 3; end = true; info.deaths++; }   // skel2: death and clear terms are in its own line above
    else if (A.kills >= TOT) { if (REW_MODE !== 'survive' && REW_MODE !== 'skel' && REW_MODE !== 'skel2' && REW_MODE !== 'kite' && REW_MODE !== 'kite2' && REW_MODE !== 'kite3') r += 3; end = true; info.clears++; }
    else if (A.t >= (A.maxSteps ?? MAX_STEPS)) end = true;
    if (b.entity) info.maxY = Math.max(info.maxY, b.entity.position.y - Y);
    rew.push(r); done.push(end); valid.push(true);
    // Z_EVLOG=1 (logging only, no behaviour change): raw per-step events so any reward can be recomputed later
    if (EVLOG) evlog.push([bk, kn, lost > 0 ? Math.max(1, sh) : 0, sh, +lost.toFixed(3), died ? 1 : 0, cleared ? 1 : 0, sw, A.t, +hp.toFixed(3), blk, combo, swf]);
    if (RECORD) recs.push(snap(i));
    if (end) {
      info.eps.push([A.kills, A.t, died ? 1 : 0, A.kills >= TOT ? 1 : 0, A.hits, A.botKills || 0, A.level ?? -1, A.blocked || 0, A.combos || 0, A.fullHits || 0]);
      info.blocked = (info.blocked || 0) + (A.blocked || 0);
      info.botkills = (info.botkills || 0) + (A.botKills || 0); info.swordhits = (info.swordhits || 0) + (A.swordHits || 0);
      info.episodes++; info.kills += A.kills; info.hits += A.hits; info.len += A.t; info.shots += A.shots; info.blocks += A.placed.length;
      A.uses.forEach((u, k) => { info.uses[k] += u; });
      if (RECORD) recs[recs.length - 1].final = true;
      await resetArena(i);
    }
  }
  const obs = [];
  for (let i = 0; i < K; i++) obs.push(features(i));
  return {obs, rew, done, valid, info, rec: RECORD ? recs : undefined, evlog: EVLOG ? evlog : undefined};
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
      if (m.lv) m.lv.forEach((v, i) => { if (arenas[i]) arenas[i].nextLevel = v; else (globalThis.pendingLv = globalThis.pendingLv || [])[i] = v; });
      if (m.cmd === 'init') { await init(m.k); const obs = []; for (let i = 0; i < K; i++) obs.push(features(i)); out({ok: true, obs, OBS}); }
      else if (m.cmd === 'step') out(await step(m.a));
      else if (m.cmd === 'quit') { for (const b of bots) b.quit(); await rcon.end(); process.exit(0); }
    } catch (e) { out({error: String(e && e.stack || e)}); }
  }
  busy = false;
}
