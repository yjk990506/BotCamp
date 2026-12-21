'use strict';
// Tag, 1 vs 1. Copy of the game without a Minecraft server, with Minecraft's own movement physics (prismarine-physics, as used by Mineflayer).
// Seat 0 = tagger (the Chaser, red), seat 1 = runner (the Evader, cyan). A walled square room with 2-high stone walls inside and a ceiling at y = 3.
// Both bots start at the same moment at different spots (`dist` apart). The tagger has `T` seconds to touch (hit) the runner.
// Touch = a hit on the runner (fist, reach 3, the crosshair must be on the runner, no block between). Tagger wins on touch, runner on time-out.
// Blocks: each bot carries `wool` wool blocks (red / blue). Place = one block into the cell ahead (lowest free layer, 2 layers max).
//   Break = hold on the first block ahead (reach 4.5) for `dig` s (1.2 = wool by hand, 3 = planks by hand); the block goes back to the breaker's stock.
//   Stone walls cannot be broken. The ceiling stops anyone standing on a 2-high stack or on the stone walls.
// Exactly one winner per game. Reward: winner +1, loser -1; optional `surv` per 0.1 s step to the runner while alive (minus the same for the tagger).
// Action per bot: [move 0-6, jump 0-1, turn 0-4, hit 0-1, block 0-2 (none / place / break)]
// Observation: first person at FOV 70 (16:9) for the other bot (+-51.2 deg sideways, nothing behind blocks at eye height), the last place it was seen,
//   16 rays all round at eye height, 16 at foot height (+ whether the foot ray stops at wool; rays never pass stone), own stock and break progress.
const readline = require('readline');
const mcData = require('minecraft-data')('1.21.4');
const {Physics, PlayerState} = require('prismarine-physics');
const Block = require('prismarine-block')('1.21.4');
const {Vec3} = require('vec3');

const NMAX = 2, REPEAT = 2;
const MOVES = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1]];
const TURNS = [-0.5, -0.17, 0, 0.17, 0.5];
const NVEC = [7, 2, 5, 2, 3];
const C = {reach: 3.0, aimPad: 0.3, fovH: 0.894, nray: 16, rayLen: 10, memo: 100, blockReach: 4.5, placeCd: 4, ceil: 3};
let CFG = {half: 9, walls: [11, 14], pillars: [6, 8], boxes: [0, 0], box: [2, 3], T: 300, freeze: 0, dist: [10, 16], wool: 16, dig: 1.2, surv: 0, full: 0, rspeed: 0, script: '', rec: false};
const NOBS = 14 + 8 + 3 + 3 * C.nray + 3, GDIM = 2 * 10 + 3;   // self 14, other bot seen now 8, last seen 3, rays, stock / break progress / place ready

let seed = 1;
const rnd = () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const ri = (a, b) => a + Math.floor(rnd() * (b - a + 1));
const wrap = (a) => { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; };
const STONE = new Block(mcData.blocksByName.stone.id, 0, 0), AIR = new Block(mcData.blocksByName.air.id, 0, 0);
const WOOL = [new Block(mcData.blocksByName.red_wool.id, 0, 0), new Block(mcData.blocksByName.blue_wool.id, 0, 0)];
const withPos = (b, p) => { const o = Object.create(b); o.position = p; return o; };
const physics = Physics(mcData, {getBlock: () => AIR});
const MSPEED = mcData.attributesByName.movementSpeed.resource;
const arenas = [];

function makeBot(j) {
  const b = {slot: j, username: 'Bot' + String(j + 1).padStart(2, '0'), version: '1.21.4', health: 20, food: 20, jumpTicks: 0, jumpQueued: false, fireworkRocketDuration: 0,
    inventory: {slots: []}, game: {gameMode: 'survival'}, control: {forward: false, back: false, left: false, right: false, jump: false, sprint: false, sneak: false}, _client: {on() {}}};
  b.entity = {position: new Vec3(0, 0, 0), velocity: new Vec3(0, 0, 0), onGround: true, isInWater: false, isInLava: false, isInWeb: false,
    isCollidedHorizontally: false, isCollidedVertically: true, yaw: 0, pitch: 0, effects: {}, attributes: {}, elytraFlying: false, bot: b};
  return b;
}
function makeArena() {
  const A = {bots: [makeBot(0), makeBot(1)], games: 0};
  A.world = {getBlock: (p) => { const y = Math.floor(p.y); if (y < 0 || y >= C.ceil) return withPos(STONE, p);
    if (y >= 2) return withPos(AIR, p); if (cell(A, p.x, p.z)) return withPos(STONE, p); const w = wool(A, p.x, y, p.z); return withPos(w ? WOOL[w - 1] : AIR, p); }};
  return A;
}
// cell: 1 = stone wall (2 high). Outside the room counts as wall. wool(x, layer, z): 0 = none, 1 = red, 2 = blue (layers 0 and 1).
const idx = (A, x, z) => { const ix = Math.floor(x) + A.H, iz = Math.floor(z) + A.H; return ix < 0 || ix >= A.W || iz < 0 || iz >= A.W ? -1 : iz * A.W + ix; };
function cell(A, x, z) { const i = idx(A, x, z); return i < 0 ? 1 : A.g[i]; }
function wool(A, x, y, z) { const i = idx(A, x, z); return i < 0 ? 0 : A.w[2 * i + y]; }
const eyeWall = (A, x, z) => cell(A, x, z) || wool(A, x, 1, z) > 0;    // blocks sight and walking
const footWall = (A, x, z) => cell(A, x, z) || wool(A, x, 0, z) > 0;   // something at foot height (a 1-high wool can be jumped)
const anyWool = (A, x, z) => wool(A, x, 0, z) > 0 || wool(A, x, 1, z) > 0;
function los(A, x0, z0, x1, z1) { const d = Math.hypot(x1 - x0, z1 - z0), n = Math.ceil(d / 0.25); for (let k = 1; k < n; k++) if (eyeWall(A, x0 + (x1 - x0) * k / n, z0 + (z1 - z0) * k / n)) return false; return true; }
function sees(A, b, v) { if (CFG.full) return true;   // full = both always know where the other is (tag, not hide-and-seek)
  const p = b.entity.position, q = v.entity.position, dx = q.x - p.x, dz = q.z - p.z;
  if (Math.abs(wrap(Math.atan2(-dx, -dz) - b.entity.yaw)) > C.fovH) return false; return los(A, p.x, p.z, q.x, q.z); }

function reachable(A, sx, sz) {   // flood fill over free cells; the room must stay one connected space
  const W = A.W, seen = new Uint8Array(W * W), st = [[sx, sz]]; let n = 0; seen[(sz + A.H) * W + sx + A.H] = 1;
  while (st.length) { const [x, z] = st.pop(); n++; for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const nx = x + dx, nz = z + dz, ix = nx + A.H, iz = nz + A.H;
    if (ix < 0 || iz < 0 || ix >= W || iz >= W || seen[iz * W + ix] || A.g[iz * W + ix]) continue; seen[iz * W + ix] = 1; st.push([nx, nz]); } }
  return n;
}
function reset(A) {
  const H = CFG.half, W = 2 * H; Object.assign(A, {H, W, g: new Uint8Array(W * W), w: new Uint8Array(2 * W * W), tick: 0, over: false, games: A.games + 1, log: []});
  const nfree = () => A.g.reduce((s, v) => s + (v ? 0 : 1), 0);
  const tryPut = (cs) => { if (cs.some(([x, z]) => x < -H + 1 || x > H - 2 || z < -H + 1 || z > H - 2 || A.g[(z + H) * W + x + H])) return false;
    for (const [x, z] of cs) A.g[(z + H) * W + x + H] = 1;
    let s = null; for (let x = -H; x < H && !s; x++) for (let z = -H; z < H && !s; z++) if (!A.g[(z + H) * W + x + H]) s = [x, z];
    if (reachable(A, s[0], s[1]) !== nfree()) { for (const [x, z] of cs) A.g[(z + H) * W + x + H] = 0; return false; } return true; };
  for (let k = ri(...CFG.walls), tries = 0; k > 0 && tries < 200; tries++) { const len = ri(2, 4), hor = rnd() < 0.5, x0 = ri(-H + 1, H - 2), z0 = ri(-H + 1, H - 2), cs = [];
    for (let q = 0; q < len; q++) cs.push([x0 + (hor ? q : 0), z0 + (hor ? 0 : q)]); if (tryPut(cs)) k--; }
  for (let k = ri(...CFG.boxes), tries = 0; k > 0 && tries < 200; tries++) { const n = ri(...CFG.box), x0 = ri(-H + 1, H - 1 - n), z0 = ri(-H + 1, H - 1 - n), cs = [];   // big square blocks (n x n) to run around
    for (let a = 0; a < n; a++) for (let c = 0; c < n; c++) cs.push([x0 + a, z0 + c]); if (tryPut(cs)) k--; }
  for (let k = ri(...CFG.pillars), tries = 0; k > 0 && tries < 200; tries++) if (tryPut([[ri(-H + 1, H - 2), ri(-H + 1, H - 2)]])) k--;
  const spot = () => { for (;;) { const x = ri(-H, H - 1), z = ri(-H, H - 1); if (!A.g[(z + H) * W + x + H]) return [x + 0.5, z + 0.5]; } };
  let s0, s1; for (let tries = 0; ; tries++) { s0 = spot(); s1 = spot(); const d = Math.hypot(s0[0] - s1[0], s0[1] - s1[1]); if ((d >= CFG.dist[0] && d <= CFG.dist[1]) || tries > 500) break; }
  [s0, s1].forEach((s, j) => { const b = A.bots[j], e = b.entity;
    Object.assign(b, {rew: 0, doneNow: false, seenAt: null, seenAge: 999, jumpTicks: 0, jumpQueued: false, sinceAttack: 100, stock: CFG.wool, dig: null, digProg: 0, placeAt: -99});
    for (const k in b.control) b.control[k] = false;
    e.effects = {}; e.attributes = {};   // rspeed = Speed effect level for the runner: Minecraft adds a +20% per level movement-speed modifier (multiplies the total, like sprinting)
    if (j === 1 && CFG.rspeed) e.attributes[MSPEED] = {value: 0.1, modifiers: [{uuid: 'botcamp-speed-effect', amount: 0.2 * CFG.rspeed, operation: 2}]};
    e.position = new Vec3(s[0], 0, s[1]); e.velocity = new Vec3(0, 0, 0); e.yaw = rnd() * 2 * Math.PI - Math.PI; e.pitch = 0; e.onGround = true; });
  A.st = {tag: 0, len: 0, firstSeen: -1, seenTicks: 0, minDist: 99, placed0: 0, placed1: 0, broken0: 0, broken1: 0};
}

const fwd = (b) => [-Math.sin(b.entity.yaw), 0, -Math.cos(b.entity.yaw)];
function aimed(A, a, v) {   // is the runner under the tagger's crosshair within reach (box widened by aimPad)
  const p = a.entity.position, q = v.entity.position, o = [p.x, p.y + 1.62, p.z], d = fwd(a);
  if (Math.hypot(q.x - p.x, q.z - p.z) > C.reach + 1) return false;
  const lo = [q.x - 0.3 - C.aimPad, q.y - C.aimPad, q.z - 0.3 - C.aimPad], hi = [q.x + 0.3 + C.aimPad, q.y + 1.8 + C.aimPad, q.z + 0.3 + C.aimPad]; let t0 = 0, t1 = C.reach;
  for (let k = 0; k < 3; k++) { if (Math.abs(d[k]) < 1e-9) { if (o[k] < lo[k] || o[k] > hi[k]) return false; } else { let u = (lo[k] - o[k]) / d[k], w = (hi[k] - o[k]) / d[k]; if (u > w) [u, w] = [w, u]; t0 = Math.max(t0, u); t1 = Math.min(t1, w); if (t0 > t1) return false; } }
  return los(A, p.x, p.z, q.x, q.z);
}
const frozen = (A, j) => j === 0 && A.tick < CFG.freeze * 20;

// ---- blocks ----
function placeTarget(A, b) {   // the cell ahead of the bot (not its own cell): [x, z, layer] or null
  const p = b.entity.position, [dx, , dz] = fwd(b), own = idx(A, p.x, p.z);
  for (const s of [1.0, 1.4]) { const x = p.x + dx * s, z = p.z + dz * s, i = idx(A, x, z); if (i < 0 || i === own) continue;
    if (A.g[i]) return null; const layer = !A.w[2 * i] ? 0 : !A.w[2 * i + 1] ? 1 : -1; if (layer < 0) return null;
    const cx = Math.floor(x), cz = Math.floor(z);
    for (const o of A.bots) { const q = o.entity.position;   // never inside a bot
      if (q.x + 0.3 > cx && q.x - 0.3 < cx + 1 && q.z + 0.3 > cz && q.z - 0.3 < cz + 1 && q.y < layer + 1 && q.y + 1.8 > layer) return null; }
    return [cx, cz, layer]; }
  return null;
}
function breakTarget(A, b) {   // the first wool column straight ahead within reach (stone stops the ray): [x, z, top layer] or null
  const p = b.entity.position, [dx, , dz] = fwd(b), own = idx(A, p.x, p.z);
  for (let s = 0.3; s <= C.blockReach; s += 0.2) { const x = p.x + dx * s, z = p.z + dz * s, i = idx(A, x, z); if (i < 0 || A.g[i]) return null;
    if (i === own) continue; if (A.w[2 * i + 1]) return [Math.floor(x), Math.floor(z), 1]; if (A.w[2 * i]) return [Math.floor(x), Math.floor(z), 0]; }
  return null;
}
function blockAction(A, b, k) {
  if (k !== 2) { b.dig = null; b.digProg = 0; }
  if (k === 1 && b.stock > 0 && A.tick - b.placeAt >= C.placeCd) { const t = placeTarget(A, b);
    if (t) { A.w[2 * idx(A, t[0] + 0.5, t[1] + 0.5) + t[2]] = b.slot + 1; b.stock--; b.placeAt = A.tick; A.st['placed' + b.slot]++; if (CFG.rec) A.log.push({t: A.tick, ev: 'place', who: b.slot, at: t}); } }
  if (k === 2) { const t = breakTarget(A, b);
    if (!t) { b.dig = null; b.digProg = 0; return; }
    const key = t.join(','); if (key !== b.dig) { b.dig = key; b.digProg = 0; }
    b.digProg += REPEAT;
    if (b.digProg >= CFG.dig * 20) { A.w[2 * idx(A, t[0] + 0.5, t[1] + 0.5) + t[2]] = 0; b.stock = Math.min(64, b.stock + 1); b.dig = null; b.digProg = 0; A.st['broken' + b.slot]++;
      if (CFG.rec) A.log.push({t: A.tick, ev: 'break', who: b.slot, at: t}); } }
}

function finish(A, tagged) {
  A.over = true; A.st.tag = tagged ? 1 : 0; A.st.len = A.tick; const [t, r] = A.bots;
  t.rew += tagged ? 1 : -1; r.rew += tagged ? -1 : 1; t.doneNow = r.doneNow = true;
  if (CFG.rec) A.log.push({t: A.tick, ev: tagged ? 'tag' : 'time'});
}
function applyAction(A, b, act) {
  const e = b.entity, [mv, jump, turn, hit, blk] = act, [fw, st] = MOVES[mv];
  e.yaw = wrap(e.yaw + TURNS[turn]);
  if (frozen(A, b.slot)) { for (const k in b.control) b.control[k] = false; return; }
  if (b.slot === 0 && hit) { b.sinceAttack = 0; if (aimed(A, b, A.bots[1])) { finish(A, true); return; } }
  blockAction(A, b, blk || 0);
  const c = b.control; c.forward = fw === 1; c.back = fw === -1; c.right = st === 1; c.left = st === -1; c.jump = !!jump; c.sprint = c.forward;
}
function tickArena(A) {
  A.tick++;
  for (const b of A.bots) { b.sinceAttack++;
    const stt = new PlayerState(b, b.control); physics.simulatePlayer(stt, A.world); stt.apply(b); }
  const [t, r] = A.bots, d = Math.hypot(t.entity.position.x - r.entity.position.x, t.entity.position.z - r.entity.position.z);
  if (d < A.st.minDist && !frozen(A, 0)) A.st.minDist = d;
  if (!A.over && A.tick >= (CFG.freeze + CFG.T) * 20) finish(A, false);
}
function memory(A) {   // what each bot knows about the other: seen now, or where and how long ago it was last seen
  for (const b of A.bots) { const v = A.bots[1 - b.slot];
    if (sees(A, b, v)) { b.seenAt = [v.entity.position.x, v.entity.position.z]; b.seenAge = 0; if (b.slot === 0 && !frozen(A, 0)) { A.st.seenTicks++; if (A.st.firstSeen < 0) A.st.firstSeen = A.tick; } }
    else b.seenAge = Math.min(999, b.seenAge + REPEAT); }
}

function ray(A, x, z, a, hit) { const dx = -Math.sin(a), dz = -Math.cos(a); let d = 0; for (; d < C.rayLen; d += 0.25) if (hit(A, x + dx * d, z + dz * d)) break; return d / C.rayLen; }
function features(A, j) {
  const b = A.bots[j], v = A.bots[1 - j], e = b.entity, p = e.position, H = A.H, f = [];
  const fx = -Math.sin(e.yaw), fz = -Math.cos(e.yaw), rx = -fz, rz = fx, ego = (dx, dz) => [(dx * fx + dz * fz) / 20, (dx * rx + dz * rz) / 20];
  const tl = A.tick / 20, frz = Math.max(0, CFG.freeze - tl), left = Math.max(0, CFG.freeze + CFG.T - tl);
  f.push(j === 0 ? 1 : 0, Math.sin(e.yaw), Math.cos(e.yaw), p.x / H, p.z / H, ...ego(e.velocity.x * 20, e.velocity.z * 20), e.onGround ? 1 : 0, frz / 3, left / CFG.T, Math.min(1, b.sinceAttack / 10), ...ego(-p.x, -p.z), p.y);
  const now = b.seenAge === 0, mem = b.seenAge < C.memo && b.seenAt;
  if (now) { const q = v.entity.position, rel = wrap(v.entity.yaw - e.yaw); f.push(1, ...ego(q.x - p.x, q.z - p.z), Math.hypot(q.x - p.x, q.z - p.z) / 20, Math.sin(rel), Math.cos(rel), ...ego(v.entity.velocity.x * 20, v.entity.velocity.z * 20)); }
  else f.push(0, 0, 0, 0, 0, 0, 0, 0);
  if (mem) f.push(1 - b.seenAge / C.memo, ...ego(b.seenAt[0] - p.x, b.seenAt[1] - p.z)); else f.push(0, 0, 0);
  for (const hit of [eyeWall, footWall]) for (let r = 0; r < C.nray; r++) f.push(ray(A, p.x, p.z, e.yaw + 2 * Math.PI * r / C.nray, hit));
  for (let r = 0; r < C.nray; r++) { const a = e.yaw + 2 * Math.PI * r / C.nray, d = ray(A, p.x, p.z, a, footWall) * C.rayLen;   // is the first thing on the foot ray wool (breakable)? never through stone
    f.push(d < C.rayLen && anyWool(A, p.x - Math.sin(a) * d, p.z - Math.cos(a) * d) ? 1 : 0); }
  f.push(b.stock / Math.max(1, CFG.wool), b.digProg / (CFG.dig * 20), A.tick - b.placeAt >= C.placeCd ? 1 : 0);
  if (f.length !== NOBS) throw new Error('feature count ' + f.length);
  return f.map((x) => Math.round(x * 1000) / 1000);
}
function gstate(A) {
  const g = []; for (const b of A.bots) { const e = b.entity; g.push(e.position.x / A.H, e.position.z / A.H, Math.sin(e.yaw), Math.cos(e.yaw), e.velocity.x * 20 / 6, e.velocity.z * 20 / 6,
    b.seenAge === 0 ? 1 : 0, b.seenAge < C.memo ? 1 - b.seenAge / C.memo : 0, b.stock / Math.max(1, CFG.wool), b.digProg / (CFG.dig * 20)); }
  const tl = A.tick / 20; g.push(Math.max(0, CFG.freeze - tl) / 3, Math.max(0, CFG.freeze + CFG.T - tl) / CFG.T, A.H / 10);
  return g.map((x) => Math.round(x * 1000) / 1000);
}

// ---- hand-written bots (fixed opponents and the balance test; never a teacher). They never place or break blocks. ----
function headTo(b, tx, tz) { const p = b.entity.position, err = wrap(Math.atan2(-(tx - p.x), -(tz - p.z)) - b.entity.yaw); let turn = 2, best = 1e9;
  for (let q = 0; q < 5; q++) { const d = Math.abs(wrap(err - TURNS[q])); if (d < best) { best = d; turn = q; } } return [err, turn]; }
function clearAhead(A, x, z, a, len) { const dx = -Math.sin(a), dz = -Math.cos(a); for (let d = 0.3; d <= len; d += 0.25) if (eyeWall(A, x + dx * d, z + dz * d)) return d; return len; }
function pathStep(A, p, q) {   // hand-written tagger with full information: shortest grid path (BFS over walkable cells), aim at the farthest path cell in clear line
  const W = A.W, H = A.H, si = idx(A, p.x, p.z), ti = idx(A, q.x, q.z); if (si < 0 || ti < 0 || si === ti) return [q.x, q.z];
  const free = (i) => !A.g[i] && !A.w[2 * i + 1], prev = new Int32Array(W * W).fill(-1); prev[si] = si; const qu = [si];
  for (let k = 0; k < qu.length && prev[ti] < 0; k++) { const i = qu[k], x = i % W, z = (i / W) | 0;
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const nx = x + dx, nz = z + dz; if (nx < 0 || nz < 0 || nx >= W || nz >= W) continue; const j = nz * W + nx; if (prev[j] >= 0 || !free(j)) continue; prev[j] = i; qu.push(j); } }
  if (prev[ti] < 0) return [q.x, q.z];
  const path = []; for (let i = ti; i !== si; i = prev[i]) path.push(i); path.reverse();
  const c = (i) => [i % W - H + 0.5, ((i / W) | 0) - H + 0.5]; let best = c(path[0]);
  const wide = (x1, z1) => [-0.3, 0, 0.3].every((o) => { const dx = x1 - p.x, dz = z1 - p.z, n = Math.hypot(dx, dz) || 1, ox = -dz / n * o, oz = dx / n * o; return los(A, p.x + ox, p.z + oz, x1 + ox, z1 + oz); });
  for (const i of path) { const [x, z] = c(i); if (wide(x, z)) best = [x, z]; else break; }
  return path[path.length - 1] === ti && wide(q.x, q.z) ? [q.x, q.z] : best;
}
function scriptAct(A, b) {
  const p = b.entity.position, v = A.bots[1 - b.slot], q = v.entity.position, d = Math.hypot(q.x - p.x, q.z - p.z);
  if (b.slot === 0) {   // tagger: chase what it sees, else go to the last seen spot, else sweep the room
    let tx, tz;
    if (b.seenAge === 0) { [tx, tz] = CFG.full ? pathStep(A, p, q) : [q.x, q.z]; }
    else if (b.seenAt && b.seenAge < C.memo && Math.hypot(b.seenAt[0] - p.x, b.seenAt[1] - p.z) > 1) [tx, tz] = b.seenAt;
    else { if (!b.wp || Math.hypot(b.wp[0] - p.x, b.wp[1] - p.z) < 1.5 || A.tick % 80 < 2) b.wp = [(rnd() - 0.5) * 1.6 * A.H, (rnd() - 0.5) * 1.6 * A.H]; [tx, tz] = b.wp; }
    const [err, turn] = headTo(b, tx, tz), blocked = clearAhead(A, p.x, p.z, b.entity.yaw, 1.0) < 0.9;
    return [Math.abs(err) < 0.9 ? 1 : 0, b.entity.isCollidedHorizontally || blocked ? 1 : 0, turn, b.seenAge === 0 && d < C.reach + 0.3 ? 1 : 0, 0];
  }
  // runner: knows the tagger if it saw it within 1 s; picks the heading that keeps it farthest from the tagger with open floor ahead; looks back now and then
  // CFG.rknow = 1: the runner always knows where the tagger is (an upper bound on runner skill, for the balance test only)
  const known = CFG.rknow ? [q.x, q.z] : (b.seenAge < 20 && b.seenAt);
  if (!known) { if (!b.wp || A.tick % 40 < 2) b.wp = b.entity.yaw + (rnd() < 0.5 ? 1 : -1) * 2.4; const [, turn] = headTo(b, p.x - Math.sin(b.wp), p.z - Math.cos(b.wp)); return [0, 0, turn, 0, 0]; }
  const [cx, cz] = known; let best = -1e9, ba = 0;
  for (let k = 0; k < 24; k++) { const a = 2 * Math.PI * k / 24, open = clearAhead(A, p.x, p.z, a, 5), dx = -Math.sin(a), dz = -Math.cos(a);
    let near = 99; for (let s = 0; s <= open; s += 0.5) near = Math.min(near, Math.hypot(p.x + dx * s - cx, p.z + dz * s - cz));   // closest the path passes to the tagger
    const nx = p.x + dx * open, nz = p.z + dz * open, room = Math.min(A.H - Math.abs(nx), A.H - Math.abs(nz));
    const s = Math.hypot(nx - cx, nz - cz) + 1.5 * Math.min(near, 4) + 0.6 * open + 0.4 * Math.min(room, 4) - (open < 1.5 ? 8 : 0); if (s > best) { best = s; ba = a; } }
  if (!CFG.rknow && b.seenAge > 8 && A.tick % 30 < 6) { const [, turn] = headTo(b, cx, cz); return [0, 0, turn, 0, 0]; }   // glance back
  const [err, turn] = headTo(b, p.x - Math.sin(ba), p.z - Math.cos(ba));
  return [Math.abs(err) < 1.0 ? 1 : 0, b.entity.isCollidedHorizontally ? 1 : 0, turn, 0, 0];
}
const scripted = (j) => CFG.script === 'both' || (CFG.script === 'tagger' && j === 0) || (CFG.script === 'runner' && j === 1);

function stepArena(A, acts) {
  for (const b of A.bots) { b.rew = 0; b.doneNow = false; }
  if (CFG.surv) { A.bots[0].rew -= CFG.surv; A.bots[1].rew += CFG.surv; }   // small per-step reward for the runner while the game runs, the same amount off the tagger
  const order = rnd() < 0.5 ? [0, 1] : [1, 0];
  for (let rep = 0; rep < REPEAT && !A.over; rep++) {
    if (rep === 0) { memory(A); for (const j of order) if (!A.over) applyAction(A, A.bots[j], scripted(j) ? scriptAct(A, A.bots[j]) : acts[j]); }
    if (!A.over) tickArena(A);
  }
}
function pack() { const obs = [], gs = []; for (const A of arenas) { for (let j = 0; j < NMAX; j++) obs.push(...features(A, j)); gs.push(...gstate(A)); } return {obs, gs}; }
function init(m) { if (m.seed !== undefined) seed = m.seed; Object.assign(CFG, m.cfg || {}); arenas.length = 0; for (let i = 0; i < m.k; i++) { const A = makeArena(); reset(A); arenas.push(A); }
  return {ok: true, OBS: NOBS, GDIM, NMAX, NVEC, ...pack()}; }
function step(m) {
  const rew = [], done = [], gdone = [], eps = []; let snap;
  arenas.forEach((A, i) => { stepArena(A, m.a ? m.a.slice(i * NMAX, (i + 1) * NMAX) : [[0, 0, 2, 0, 0], [0, 0, 2, 0, 0]]);
    for (const b of A.bots) { rew.push(b.rew); done.push(b.doneNow ? 1 : 0); }
    if (CFG.rec && i === 0) snap = {t: A.tick, H: A.H, over: A.over, log: A.log.splice(0), g: A.tick <= REPEAT ? Array.from(A.g) : undefined,
      bots: A.bots.map((b) => [+b.entity.position.x.toFixed(2), +b.entity.position.z.toFixed(2), +b.entity.yaw.toFixed(2), b.seenAge === 0 ? 1 : 0, +b.entity.position.y.toFixed(2)])};
    gdone.push(A.over ? 1 : 0); if (A.over) { eps.push({e: i, ...A.st}); reset(A); } });
  return {...pack(), rew, done, gdone, eps, snap};
}

if (require.main === module) {
  const rl = readline.createInterface({input: process.stdin});
  rl.on('close', () => process.exit(0));
  rl.on('line', (l) => { let r; try { const m = JSON.parse(l); r = m.cmd === 'init' ? init(m) : step(m); } catch (err) { r = {error: String(err && err.stack || err)}; } process.stdout.write(JSON.stringify(r) + '\n'); });
} else module.exports = {init, step, arenas, C, CFG, NVEC, NMAX, MOVES, TURNS, wrap, features, gstate, reset, scriptAct, cell, wool, sees, aimed, placeTarget, breakTarget};
