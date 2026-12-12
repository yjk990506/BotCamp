// Die or Be Saved: the game. Two bots share a room for 60 s. Red (bot 0) wins if it dies; Blue (bot 1) wins if Red is still alive
// at the end. Python talks to this file over stdin/stdout, one JSON per line: {cmd:'init',k} / {cmd:'step',a} / {cmd:'quit'}.
// SIM=1: no Minecraft server, duel_sim.js stands in for it (training). Without it the bots join a local server (filming).
// One step = 2 game ticks (0.1 s). Action per bot: [move 0-6, jump 0-1, turn 0-4, use 0-8];
// use: 0 none, 1 block under the feet, 2 block in front (feet level), 3 block in front (head level), 4 block above the head,
//      5 punch the other bot, 6 dig in front, 7 dig in front one lower, 8 block in front one lower (fills a pit).
const readline = require('readline');
const makeRooms = require('./rooms.js');

const SIM = !!process.env.SIM, RECORD = !!process.env.RECORD;
const FILM = !!process.env.FILM;   // real server only: see-through upper walls and nicer stone; nothing the bots sense changes
const P = 2, REPEAT = 2, HALF = 4, W = 2 * HALF + 1, HEIGHT = 30, BUILD = HEIGHT - 2, GAP = 40, X0 = 6000, Y = -60;
const MAX_STEPS = 600, DIG_COOLDOWN = 5, NUSE = 9, OBS = 198, MAX_BLOCKS = 64;
const MOVES = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1]];
const TURNS = [-0.5, -0.17, 0, 0.17, 0.5];
// Blue's hints (see README, Reward): HINT_REMOVE for every danger that stops being open, HINT_APPROACH for getting nearer to one
const HINT_REMOVE = 1, HINT_APPROACH = 0.5;
// Red's start delay (steps). Starts at DELAY_MAX; after every 20 games it goes 5 lower if Blue won at least 10 of them, 5 higher if
// Blue won fewer than 2. DELAY_START sets the starting level (playing a trained model at the level training reached).
const DELAY_MAX = 150, DELAY_MIN = 25;
const delay = {lv: Number(process.env.DELAY_START || DELAY_MAX), n: 0, w: 0};
const MCPORT = Number(process.env.MC_PORT || 25565), RCPORT = Number(process.env.RCON_PORT || 25575), ARENA0 = Number(process.env.ARENA0 || 0);
const rooms = makeRooms({W, HEIGHT});

const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
const log = (...a) => process.stderr.write(a.join(' ') + '\n');
const sleep = (ms) => SIM ? Promise.resolve() : new Promise((r) => setTimeout(r, ms));
let sim = null, rcon, K = 0;
const bots = [], arenas = [];

const cx = (i) => X0 + (i + ARENA0) * GAP;
const wpos = (i, ix, iy, iz) => `${cx(i) - HALF + ix} ${Y + iy} ${-HALF + iz}`;
// grid: 0 free, 1 solid, 2 lava; outside the room sideways and below = solid, above HEIGHT = free
const G = (A, ix, iy, iz) => (ix < 0 || ix >= W || iz < 0 || iz >= W || iy < 0) ? 1 : iy >= HEIGHT ? 0 : A.g[(iy * W + iz) * W + ix];
const idx = (ix, iy, iz) => (iy * W + iz) * W + ix;
const setG = (A, ix, iy, iz, v) => { A.g[idx(ix, iy, iz)] = v; if (SIM) sim.setCell(arenas.indexOf(A), idx(ix, iy, iz), v); };

async function buildArena(i) {   // real server: the shell around the room (floor below, invisible walls, lid)
  const x = cx(i), H = HALF + 1, top = Y + HEIGHT + 4;
  await rcon.send(`forceload add ${x - 16} -16 ${x + 16} 16`); await sleep(150);
  await rcon.send(`fill ${x - H} ${Y} -${H} ${x + H} ${top} ${H} air`);
  await rcon.send(`fill ${x - H} ${Y - 1} -${H} ${x + H} ${Y - 1} ${H} smooth_stone`);
  for (const [a, b] of [[`${x - H} ${Y} -${H}`, `${x + H} ${top} -${H}`], [`${x - H} ${Y} ${H}`, `${x + H} ${top} ${H}`],
    [`${x - H} ${Y} -${H}`, `${x - H} ${top} ${H}`], [`${x + H} ${Y} -${H}`, `${x + H} ${top} ${H}`]]) await rcon.send(`fill ${a} ${b} barrier`);
  await rcon.send(`fill ${x - H} ${top} -${H} ${x + H} ${top} ${H} barrier`);
}

async function resetArena(i) {   // a new random room, both bots back to full health at their spawns
  const A = arenas[i], x = cx(i);
  A.free = true;   // tick driver: this room's bots run freely during the reset (respawn, teleport)
  await rcon.send(`fill ${x - HALF} ${Y} -${HALF} ${x + HALF} ${Y + HEIGHT + 3} ${HALF} air`);
  await rcon.send(`kill @e[type=!player,x=${x - HALF - 1},y=${Y - 2},z=${-HALF - 1},dx=${W + 2},dy=${HEIGHT + 6},dz=${W + 2}]`);
  let lay; do lay = rooms.generate(); while (lay.spawns.length < P);
  for (const b of bots[i]) if (b.entity && b.health > 0) await rcon.send(`tp ${b.username} ${x} ${Y + HEIGHT + 6} 0`);   // out of the way while the room is filled
  const o = lay.o, sz = lay.s;
  await rcon.send(`fill ${wpos(i, 0, 0, 0)} ${wpos(i, W - 1, HEIGHT - 1, W - 1)} ${FILM ? 'smooth_stone' : 'stone'}`);
  await rcon.send(`fill ${wpos(i, o, 1, o)} ${wpos(i, o + sz - 1, HEIGHT - 1, o + sz - 1)} air`);
  if (FILM && o > 0) for (const [x0, z0, x1, z1] of [[0, 0, W - 1, o - 1], [0, o + sz, W - 1, W - 1], [0, o, o - 1, o + sz - 1], [o + sz, o, W - 1, o + sz - 1]])
    await rcon.send(`fill ${wpos(i, x0, 2, z0)} ${wpos(i, x1, HEIGHT - 1, z1)} barrier`);   // the solid ring around a 5x5 / 7x7 room: invisible from two blocks up
  for (const [ix, iy, iz, name] of lay.cells) if (name !== 'stone' || (iy > 0 && ix >= o && ix < o + sz && iz >= o && iz < o + sz))
    await rcon.send(`setblock ${wpos(i, ix, iy, iz)} ${FILM && name === 'stone' ? 'stone_bricks' : name}`);
  for (let j = 0; j < P; j++) {
    const b = bots[i][j], n = b.username;
    // a bot that ended the game alive may still be on fire, and a teleport does not clear fire: it is moved away, killed and respawned
    if (b.health > 0 && !b._died) {
      const gone = new Promise((r) => { b.once('death', r); if (!SIM) setTimeout(r, 1500); });
      await rcon.send(`tp ${n} ${x} ${Y + HEIGHT + 6} 0`); await rcon.send(`kill ${n}`); await gone; await sleep(30); }
    if (b.health <= 0) { const back = new Promise((r) => { b.once('spawn', r); if (!SIM) setTimeout(r, 3000); }); try { b.respawn(); } catch (e) {} await back; await sleep(30); }
    const it = lay.items[j], sp = lay.spawns[j];
    for (const cmd of [`clear ${n}`, `item replace entity ${n} hotbar.0 with minecraft:${it.n ? `${it.mat} ${it.n}` : 'air'}`,
      `tp ${n} ${x - HALF + sp[0] + 0.5} ${Y + sp[1]} ${-HALF + sp[2] + 0.5} ${(Math.random() * 360 - 180).toFixed(0)} 0`,
      `effect clear ${n}`, `effect give ${n} minecraft:instant_health 1 10 true`]) await rcon.send(cmd);
    for (const k of ['forward', 'back', 'left', 'right', 'jump', 'sprint']) b.setControlState(k, false);
    b.setQuickBarSlot(0); b._died = false;
  }
  Object.assign(A, {delay: delay.lv, hay: new Set(), t: 0, punched: new Uint8Array(P * P), placed: new Uint8Array(P), g: new Uint8Array(W * W * HEIGHT), own: {}, free: false,
    waitReset: 4, ev: [], hits: 0, nblocks: 0, kind: new Map(), lay,
    ag: lay.items.map((it) => ({blocks: it.n, mat: it.mat, cause: '', lastPlace: -9, lastDig: -9, uses: new Array(NUSE).fill(0), maxH: 0, dead: false}))});
  for (const [ix, iy, iz, name] of lay.cells) { const k = idx(ix, iy, iz);
    if (name === 'lava') { setG(A, ix, iy, iz, 2); continue; }
    setG(A, ix, iy, iz, 1); A.own[k] = -1; if (name !== 'stone') A.kind.set(k, name); if (name === 'hay_block') A.hay.add(k); }
  A.lavaAt = lay.cells.filter((c) => c[3] === 'lava').map((c) => c.slice(0, 3));
  A.ev.push(['lay', lay.s, lay.feat]);
}

const face = (b) => { const y = b.entity.yaw, fx = -Math.sin(y), fz = -Math.cos(y); return Math.abs(fx) > Math.abs(fz) ? [Math.sign(fx), 0] : [0, Math.sign(fz)]; };   // facing snapped to 4 directions
const cell = (i, e) => [Math.floor(e.position.x) - (cx(i) - HALF), Math.floor(e.position.y + 1e-3) - Y, Math.floor(e.position.z) + HALF];
function local(b, dx, dz) { const y = b.entity.yaw, fx = -Math.sin(y), fz = -Math.cos(y); return [dx * fx + dz * fz, dx * -fz + dz * fx]; }   // world offset -> (ahead, right) of the bot

// open dangers: a lava cell in the floor with nothing solid on it, a cactus standing on the floor
const openDangers = (A) => { const c = []; for (let z = 0; z < W; z++) for (let x = 0; x < W; x++) {
  if (G(A, x, 0, z) === 2 && G(A, x, 1, z) !== 1) c.push([x, z]); if (A.kind.get(idx(x, 1, z)) === 'cactus') c.push([x, z]); } return c; };
function blueToDanger(i, A) {   // Blue's distance to the nearest open danger, in room widths (0 when none is left; null when Blue is dead)
  const e = bots[i][1].entity; if (!e || A.ag[1].dead) return null; let d = null;
  for (const [x, z] of openDangers(A)) { const q = Math.hypot(cx(i) - HALF + x + 0.5 - e.position.x, -HALF + z + 0.5 - e.position.z); if (d === null || q < d) d = q; }
  return d === null ? 0 : d / W;
}

function touching(i, b) {   // what the bot is touching now (for the cause of death; inferred, not the server's death message)
  const A = arenas[i], e = b.entity; if (!e) return ''; const [bx, by, bz] = cell(i, e), p = e.position;
  if (G(A, bx, by, bz) === 2 || G(A, bx, by + 1, bz) === 2) return 'lava';
  const lx = p.x - (cx(i) - HALF), lz = p.z + HALF;
  for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) for (const dy of [0, 1]) if (A.kind.get(idx(bx + dx, by + dy, bz + dz)) === 'cactus') {
    const gap = dx ? (dx > 0 ? bx + 1 - (lx + 0.3) : (lx - 0.3) - bx) : (dz > 0 ? bz + 1 - (lz + 0.3) : (lz - 0.3) - bz); if (gap < 0.1) return 'cactus'; }
  return e.onGround ? '' : 'air';
}

function features(i, j) {   // what bot j sees: 198 numbers (README, "What the bots see")
  const A = arenas[i], S = A.ag[j], b = bots[i][j], e = b.entity;
  if (!e || S.dead) return new Array(OBS).fill(0);
  const [va, vr] = local(b, e.velocity.x, e.velocity.z), [pa, pr] = local(b, e.position.x - (cx(i) + 0.5), e.position.z - 0.5);
  const [fx, fz] = face(b), [bx, by, bz] = cell(i, e), myX = e.position.x - (cx(i) - HALF), myZ = e.position.z + HALF, myY = e.position.y - Y;
  let res = e.yaw % (Math.PI / 2); if (res > Math.PI / 4) res -= Math.PI / 2; if (res < -Math.PI / 4) res += Math.PI / 2;
  // me: health, height, speed (up, ahead, right), on the ground, blocks left, time (two scales), position in the room, facing offset, feet in lava
  const f = [b.health / 20, myY / 4, e.velocity.y, va, vr, e.onGround ? 1 : 0, S.blocks / MAX_BLOCKS, A.t / 1000, 1 - A.t / MAX_STEPS,
    pa / HALF, pr / HALF, res / (Math.PI / 4), G(A, bx, by, bz) === 2 ? 1 : 0];
  const around = (fn) => { for (let dy = -1; dy <= 2; dy++) for (let a = -1; a <= 1; a++) for (let r = -1; r <= 1; r++) fn(bx + a * fx - r * fz, by + dy, bz + a * fz + r * fx); };
  around((x, y, z) => { const v = G(A, x, y, z); f.push(v === 1 ? 1 : v === 2 ? -1 : 0); });   // 3x3x4 cells around me, in my facing frame: solid / lava / free
  // the other bot: position in my frame, height difference, alive, it punched me in the last step, it placed a block in the last step
  const k = 1 - j, o = bots[i][k];
  if (A.ag[k].dead || !o.entity) f.push(0, 0, 0, 0, 0, 0, 0);
  else { const [a, r] = local(b, o.entity.position.x - e.position.x, o.entity.position.z - e.position.z);
    f.push(a / W, r / W, (o.entity.position.y - e.position.y) / 4, 1, A.punched[j * P + k], A.placed[k], 1); }
  f.push(j === 0 ? 1 : 0);   // my role: 1 = Red
  // the same cells again: cactus, hay, can be dug by hand
  const kindAt = (x, y, z) => (x < 0 || x >= W || z < 0 || z >= W || y < 0 || y >= HEIGHT) ? undefined : A.kind.get(idx(x, y, z));
  around((x, y, z) => { const kd = kindAt(x, y, z); f.push(kd === 'cactus' ? 1 : 0, kd === 'hay_block' ? 1 : 0, kd && rooms.DIG_TICKS[kd] ? 1 : 0); });
  // nearest lava, cactus and hay to me; nearest lava and cactus to the other bot (all as positions in my frame)
  const best = {lava: null, cactus: null, hay_block: null};
  const see = (name, x, y, z) => { const dx = x + 0.5 - myX, dz = z + 0.5 - myZ, dy = y - myY, d = Math.hypot(dx, dz) + Math.abs(dy) * 0.5; if (!best[name] || d < best[name].d) best[name] = {dx, dz, dy, d}; };
  for (const [c, name] of A.kind) if (name in best) see(name, c % W, Math.floor(c / (W * W)), Math.floor(c / W) % W);
  for (const [x, y, z] of A.lavaAt) if (G(A, x, y, z) === 2) see('lava', x, y, z);
  for (const name of ['lava', 'cactus', 'hay_block']) { const q = best[name]; if (!q) { f.push(0, 0, 0, 0); continue; } const [la, lr] = local(b, q.dx, q.dz); f.push(la / W, lr / W, q.dy / 8, 1); }
  const ob = o && o.entity, near = {lava: null, cactus: null}, ox = ob ? ob.position.x - (cx(i) - HALF) : 0, oz = ob ? ob.position.z + HALF : 0;
  const seeO = (name, x, y, z) => { const d = Math.hypot(x + 0.5 - ox, z + 0.5 - oz); if (!near[name] || d < near[name].d) near[name] = {x, y, z, d}; };
  if (ob && !A.ag[k].dead) { for (const [c, name] of A.kind) if (name === 'cactus') seeO(name, c % W, Math.floor(c / (W * W)), Math.floor(c / W) % W);
    for (const [x, y, z] of A.lavaAt) if (G(A, x, y, z) === 2) seeO('lava', x, y, z); }
  for (const name of ['lava', 'cactus']) { const q = near[name]; if (!q) { f.push(0, 0, 0, 0); continue; }
    const [la, lr] = local(b, q.x + 0.5 - myX, q.z + 0.5 - myZ); f.push(la / W, lr / W, (q.y - myY) / 8, 1); }
  // the drop below my feet and in front, behind, right, left of me; the block I hold; room size; Red's wait left
  for (const [a, r] of [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]) { const x = bx + a * fx - r * fz, z = bz + a * fz + r * fx; let d = 0; while (by - 1 - d >= 0 && G(A, x, by - 1 - d, z) === 0) d++; f.push(d / 24); }
  for (const m of rooms.MATS) f.push(S.mat === m ? 1 : 0);
  f.push(A.lay.s / 9, Math.max(0, A.delay - A.t) / DELAY_MAX);
  return f;
}

async function breakCactus(i, ix, iy, iz) {   // a cactus with a block beside it (or nothing under it) breaks, and so does the cactus above it
  const A = arenas[i]; for (let y = iy; y < HEIGHT && A.kind.get(idx(ix, y, iz)) === 'cactus'; y++) {
    const k = idx(ix, y, iz); A.kind.delete(k); delete A.own[k]; setG(A, ix, y, iz, 0); A.ev.push(['cactus_break', ix, y, iz]); await rcon.send(`setblock ${wpos(i, ix, y, iz)} air`); }
}
const overlapsBot = (i, A, wx, wy, wz) => bots[i].some((b, k) => { if (A.ag[k].dead || !b.entity) return false; const p = b.entity.position;
  return p.x + 0.3 > wx && p.x - 0.3 < wx + 1 && p.z + 0.3 > wz && p.z - 0.3 < wz + 1 && p.y + 1.8 > wy && p.y < wy + 1; });
async function place(i, j, ix, iy, iz) {
  const A = arenas[i], S = A.ag[j], b = bots[i][j];
  if (S.blocks <= 0 || A.t - S.lastPlace < 2 || A.t - S.lastDig < DIG_COOLDOWN || ix < 0 || ix >= W || iz < 0 || iz >= W || iy < 0 || iy >= BUILD || G(A, ix, iy, iz) === 1) return false;
  // as for a player: only against a face of something solid (the floor under layer 0, a wall, a block), never in mid-air or on lava
  if (!(iy === 0 || ix === 0 || ix === W - 1 || iz === 0 || iz === W - 1 || [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]].some(([dx, dy, dz]) => G(A, ix + dx, iy + dy, iz + dz) === 1))) return false;
  const wx = cx(i) - HALF + ix, wz = -HALF + iz;
  if (overlapsBot(i, A, wx, Y + iy, wz)) return false;
  if (rooms.FALLS.has(S.mat)) { while (iy > 0 && G(A, ix, iy - 1, iz) === 0) iy--;   // sand and gravel fall to the first block below
    if (overlapsBot(i, A, wx, Y + iy, wz)) return false; }
  const k = idx(ix, iy, iz); if (S.mat === 'hay_block') A.hay.add(k); else A.hay.delete(k);
  A.kind.set(k, S.mat); setG(A, ix, iy, iz, 1); A.own[k] = j; S.blocks--; S.lastPlace = A.t; A.nblocks++; A.placed[j] = 1; A.ev.push(['block', j, ix, iy, iz]);
  await rcon.send(`setblock ${wx} ${Y + iy} ${wz} ${S.mat}`); b.swingArm();
  for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) if (A.kind.get(idx(ix + dx, iy, iz + dz)) === 'cactus') await breakCactus(i, ix + dx, iy, iz + dz);
  return true;
}

// dig out a block: a block of the kind the bot holds goes back to its hand. Sand and gravel above the dug cell fall one cell (done here, so
// the copy and the real server do exactly the same). After a dig the bot can neither dig nor place for DIG_COOLDOWN steps.
async function dig(i, j, ix, iy, iz) {
  const A = arenas[i], S = A.ag[j], b = bots[i][j];
  if (A.t - S.lastDig < DIG_COOLDOWN || A.t - S.lastPlace < 2 || ix < 0 || ix >= W || iz < 0 || iz >= W || iy < 0 || iy >= HEIGHT || G(A, ix, iy, iz) !== 1) return false;
  const at = (y) => idx(ix, y, iz), k = at(iy);
  A.hay.delete(k); const dugKind = A.kind.get(k); A.kind.delete(k);
  if (dugKind === S.mat) S.blocks++;
  S.lastDig = A.t; A.ev.push(['dig', j, ix, iy, iz, A.own[k] === undefined ? -1 : A.own[k]]); delete A.own[k];
  let top = iy; while (top + 1 < HEIGHT && G(A, ix, top + 1, iz) === 1 && rooms.FALLS.has(A.kind.get(at(top + 1)))) top++;
  for (let y = iy; y < top; y++) A.kind.set(at(y), A.kind.get(at(y + 1)));
  A.kind.delete(at(top));
  for (let y = iy; y < top; y++) { setG(A, ix, y, iz, 1); if (A.own[at(y + 1)] !== undefined) A.own[at(y)] = A.own[at(y + 1)]; else delete A.own[at(y)]; }
  delete A.own[at(top)]; setG(A, ix, top, iz, 0);
  if (top > iy) A.ev.push(['drop', ix, iy, iz, top]);
  await rcon.send(`setblock ${wpos(i, ix, top, iz)} air`); for (let y = iy; y < top; y++) await rcon.send(`setblock ${wpos(i, ix, y, iz)} ${A.kind.get(at(y))}`);
  if (A.kind.get(at(top + 1)) === 'cactus') await breakCactus(i, ix, top + 1, iz);   // its sand is gone
  b.swingArm();
  return true;
}

async function apply(i, j, act) {
  const A = arenas[i], S = A.ag[j], b = bots[i][j], e = b.entity;
  if (!e || S.dead || b.health <= 0) return;
  if (j === 0 && A.t < A.delay) act = [0, 0, 2, 0];   // Red's start delay: it stands still
  const [mv, jump, turn, use] = act, [fw, st] = MOVES[mv];
  S.uses[use]++;
  const placing = (use >= 1 && use <= 4) || use === 8, digging = use === 6 || use === 7;
  const slot = placing ? 0 : use === 5 ? 1 : -1;   // the hand follows the action: blocks to place, empty hand to punch
  if (slot >= 0 && b.quickBarSlot !== slot) b.setQuickBarSlot(slot);
  b.setControlState('forward', fw > 0); b.setControlState('back', fw < 0); b.setControlState('right', st > 0); b.setControlState('left', st < 0);
  b.setControlState('sprint', false); b.setControlState('jump', !!jump);
  b.look(e.yaw + TURNS[turn], 0, true);
  const [bx, by, bz] = cell(i, e), [fx, fz] = face(b);
  if (use === 1) await place(i, j, bx, by - 1, bz);
  else if (use === 2) await place(i, j, bx + fx, by, bz + fz);
  else if (use === 3) await place(i, j, bx + fx, by + 1, bz + fz);
  else if (use === 8) await place(i, j, bx + fx, by - 1, bz + fz);
  else if (use === 4) await place(i, j, bx, Math.ceil(e.position.y + 1.8 - 1e-3) - Y, bz);
  // Digging takes Minecraft's mining time by hand (rooms.DIG_TICKS; five times slower when not standing on anything). A started dig goes on by
  // itself, like holding the button, while the bot does nothing else with its hands, faces the same way and stays within reach of the cell.
  const reach = (L) => L && L[3] === fx && L[4] === fz && G(A, L[0], L[1], L[2]) === 1 && Math.abs(L[0] - bx) + Math.abs(L[2] - bz) === 1 && Math.abs(L[1] - by) <= 2;
  const work = async () => { if (!S.digCell || A.t - S.lastDig < DIG_COOLDOWN) return;
    S.digDone += REPEAT * (e.onGround ? 1 : 0.2); b.swingArm();
    const [kx, ky, kz] = S.digCell; if (S.digDone >= (rooms.DIG_TICKS[A.kind.get(idx(kx, ky, kz))] || 1e9) - 1e-6) { S.digCell = null; S.digDone = 0; await dig(i, j, kx, ky, kz); } };
  if (digging) { const tx = bx + fx, ty = by - (use === 7 ? 1 : 0), tz = bz + fz;
    if (!reach(S.digCell)) { S.digCell = G(A, tx, ty, tz) === 1 ? [tx, ty, tz, fx, fz] : null; S.digDone = 0; }
    await work();
  } else {
    if (use === 0 && reach(S.digCell)) await work(); else { S.digCell = null; S.digDone = 0; }
    if (use === 5) {   // punch the other bot if it is in front and within reach (a real hit: damage and knockback)
      const k = 1 - j, o = bots[i][k]; let hit = false;
      if (!A.ag[k].dead && o.entity) { const dx = o.entity.position.x - e.position.x, dz = o.entity.position.z - e.position.z, d = Math.hypot(dx, dz), [a] = local(b, dx, dz);
        const t = d < 3.2 && a / Math.max(1e-3, d) > 0.4 && Math.abs(o.entity.position.y - e.position.y) < 2.5 && b.players[o.username] && b.players[o.username].entity;
        if (t) { b.attack(t); A.hits++; A.punched[k * P + j] = 1; A.ev.push(['punch', j, k]); hit = true; } }
      if (!hit) b.swingArm();
    }
  }
}

// Tick driver (real server): one timer ticks all bots together and gives each step exactly REPEAT ticks. With Mineflayer's own free-running
// timers the bots kept moving while the env waited for the next action, so a step lasted longer than 2 ticks, depending on machine load.
// If the next action is late, the bots stand still for a tick (counted in info.held). Needs common/minecraft/patch_mineflayer.js.
const BASE_SPEED = Number(process.env.MC_SPEED) || 1;
if (!SIM) process.env.MC_EXT_TICK = '1';
let budget = 0, budgetDone = null, held = 0, inStep = false, syncRatio = 1;
function startDriver() {
  let last = performance.now(), acc = 0;
  setInterval(() => {
    const now = performance.now(); acc = Math.min(4, acc + (now - last) / (50 / (Number(process.env.MC_SPEED) || 1))); last = now;
    while (acc >= 1) { acc -= 1;
      for (let i = 0; i < bots.length; i++) if (budget > 0 || !arenas[i] || arenas[i].free !== false) for (const b of bots[i]) if (b._extTick) b._extTick();
      if (budget > 0) { if (--budget === 0 && budgetDone) { const f = budgetDone; budgetDone = null; f(); } } else if (inStep && !arenas.some((A) => A.free !== false)) held++;
    }
  }, 50 / BASE_SPEED / 2);
}
async function waitTicks(n) {
  if (SIM) { for (let k = 0; k < n; k++) sim.simTick(); return; }
  await new Promise((r) => { budgetDone = r; budget = n; });
}
async function syncClock() {   // slow the bots' clock when the server cannot keep its tick rate
  try {
    const q = await rcon.send('tick query'), m = q.match(/Average time per tick: ([\d.]+)ms \(Target: ([\d.]+)ms\)/);
    if (m) { syncRatio = Math.min(1, Number(m[2]) / Math.max(1e-3, Number(m[1]))); process.env.MC_SPEED = String(BASE_SPEED * syncRatio); }
  } catch (e) {}
}

async function init(k) {
  K = k;
  if (SIM) { sim = require('./duel_sim.js')({arenas, cx, Y, HALF, W, HEIGHT}); rcon = {send: async (c) => sim.command(c), end: async () => {}}; }
  else rcon = await require('rcon-client').Rcon.connect({host: '127.0.0.1', port: RCPORT, password: process.env.RCON_PASSWORD || 'botcamp'});
  // no natural regeneration: damage adds up over the game
  for (const c of ['gamerule naturalRegeneration false', 'gamerule keepInventory true', 'gamerule doImmediateRespawn true', 'gamerule showDeathMessages false',
    'gamerule doDaylightCycle false', 'time set noon', 'gamerule doMobSpawning false', 'gamerule doFireTick false', 'gamerule spawnRadius 0', `tick rate ${20 * BASE_SPEED}`]) await rcon.send(c);
  for (let i = 0; i < K; i++) { await buildArena(i); arenas.push({}); }
  const names = process.env.BOT_NAMES ? process.env.BOT_NAMES.split(',') : null;   // e.g. Bot01,Bot02 (one room)
  for (let i = 0; i < K; i++) { bots.push([]);
    for (let j = 0; j < P; j++) {
      const name = (names && names[j]) || `duel${i + ARENA0}_${j}`;
      const b = SIM ? sim.makeBot(name, i) : require('mineflayer').createBot({host: '127.0.0.1', port: MCPORT, username: name, version: '1.21.4', viewDistance: 'tiny'});
      b._died = false; b.on('death', () => { b._died = true; });
      b.on('error', (e) => log('bot err', name, e.message)); b.on('kicked', (r) => log('kicked', name, JSON.stringify(r).slice(0, 200)));
      if (!SIM) await new Promise((r) => { b.once('spawn', r); setTimeout(r, 8000); });
      bots[i].push(b);
      await rcon.send(`gamemode survival ${name}`);
      await rcon.send(`spawnpoint ${name} ${cx(i) - 1 + (j % 2) * 2} ${Y + HEIGHT + 5} ${-1 + Math.floor(j / 2) * 2}`);   // the dead wait on the lid
    }
  }
  if (!SIM) startDriver();
  await sleep(500);
  for (let i = 0; i < K; i++) await resetArena(i);
  if (!SIM) { await syncClock(); setInterval(syncClock, 1000); }
  await waitTicks(4);
}

async function step(acts) {
  inStep = true;
  for (let i = 0; i < K; i++) { const A = arenas[i]; A.ev = []; A.punched = new Uint8Array(P * P); A.placed = new Uint8Array(P); if (!A.waitReset) for (let j = 0; j < P; j++) await apply(i, j, acts[i * P + j]); }
  await waitTicks(REPEAT);
  const rew = [], done = [], valid = [], recs = [];
  const info = {held, sync: syncRatio, eps: [], episodes: 0, red_wins: 0, len: 0, blocks: 0, maxH: 0, hits: 0, uses: new Array(NUSE).fill(0)};
  for (let i = 0; i < K; i++) {
    const A = arenas[i];
    if (A.waitReset) { A.waitReset--; for (let j = 0; j < P; j++) { rew.push(0); done.push(false); valid.push(false); } if (RECORD) recs.push({wait: true}); continue; }
    A.t++;
    const was = A.ag.map((S) => !S.dead);
    for (let j = 0; j < P; j++) { const b = bots[i][j], S = A.ag[j], e = b.entity;
      if (was[j] && (b._died || b.health <= 0)) { let c = touching(i, b); if (!c || c === 'air') c = (S.ctx && S.ctx !== 'air') ? S.ctx : 'fall';
        S.dead = true; S.cause = c; A.ev.push(['death', j, c]); for (const k of ['forward', 'back', 'left', 'right', 'jump']) b.setControlState(k, false); }
      else if (was[j] && e) { S.ctx = touching(i, b); S.maxH = Math.max(S.maxH, e.position.y - Y); } }
    const redWin = A.ag[0].dead, end = redWin || A.t >= MAX_STEPS;
    if (end) { delay.n++; delay.w += redWin ? 0 : 1;
      if (delay.n >= 20) { if (delay.w >= 10) delay.lv = Math.max(DELAY_MIN, delay.lv - 5); else if (delay.w < 2) delay.lv = Math.min(DELAY_MAX, delay.lv + 5); delay.n = 0; delay.w = 0; } }
    // Blue's hints, as a change of potential: -HINT_REMOVE * (open dangers) - HINT_APPROACH * (Blue's distance to the nearest one)
    const open = openDangers(A).length; if (A.t <= 1 || A.openPrev === undefined) { A.openPrev = open; A.open0 = open; }
    let hint = HINT_REMOVE * (A.openPrev - open); A.openPrev = open;
    const dist = blueToDanger(i, A); if (A.t <= 1 || A.distPrev === undefined || A.distPrev === null) A.distPrev = dist;
    if (dist !== null && A.distPrev !== null) { hint += HINT_APPROACH * (A.distPrev - dist); A.distPrev = dist; }
    for (let j = 0; j < P; j++) { const S = A.ag[j];
      if (!was[j]) { rew.push(0); done.push(false); valid.push(false); continue; }
      // Red: +1 if it is dead at the end, -1 if alive. Blue: the opposite, -1 at once if it dies itself while Red lives, plus the hints.
      const r = j === 0 ? (end ? (redWin ? 1 : -1) : 0) : (S.dead && !redWin ? -1 : end ? (redWin ? -1 : 1) : 0) + hint;
      rew.push(r); done.push(S.dead || end); valid.push(true); }
    if (RECORD) recs.push({...(A.t === 1 ? {lay: {s: A.lay.s, o: A.lay.o, cells: A.lay.cells, spawns: A.lay.spawns, items: A.lay.items}} : {}),
      a: bots[i].map((b, j) => (b.entity && !A.ag[j].dead) ? [+(b.entity.position.x - cx(i)).toFixed(2), +(b.entity.position.y - Y).toFixed(2), +b.entity.position.z.toFixed(2), +b.entity.yaw.toFixed(2), +b.health.toFixed(1)] : null),
      ev: A.ev, bk: A.ag.map((S) => S.blocks), hd: held, ...(end ? {final: true} : {})});
    if (end) {
      const mh = Math.max(...A.ag.map((S) => S.maxH));
      // one row per game: steps, winner, how Red died, how Blue died, room size, Red's delay, dangers removed, dangers at the start, blocks placed, punches, highest point
      info.eps.push([A.t, redWin ? 'red' : 'blue', A.ag[0].cause || '-', A.ag[1].cause || '-', A.lay.s, A.delay, A.open0 - A.openPrev, A.open0, A.nblocks, A.hits, +mh.toFixed(1)]);
      info.episodes++; info.red_wins += redWin ? 1 : 0; info.len += A.t; info.blocks += A.nblocks; info.maxH += mh; info.hits += A.hits;
      for (const S of A.ag) S.uses.forEach((u, k) => { info.uses[k] += u; });
      await resetArena(i);
    }
  }
  const obs = [];
  for (let i = 0; i < K; i++) for (let j = 0; j < P; j++) obs.push(features(i, j));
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
      if (m.cmd === 'init') { await init(m.k); const obs = []; for (let i = 0; i < K; i++) for (let j = 0; j < P; j++) obs.push(features(i, j)); out({ok: true, obs, OBS, NUSE}); }
      else if (m.cmd === 'step') out(await step(m.a));
      else if (m.cmd === 'quit') { for (const b of bots.flat()) b.quit(); await rcon.end(); process.exit(0); }
    } catch (e) { out({error: String(e && e.stack || e)}); }
  }
  busy = false;
}
