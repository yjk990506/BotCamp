// Random rooms. Every game draws a new one: inner size 5, 7 or 9 (the rest of the 9x9 grid is solid stone), a stone floor one block deep
// (so pits are possible), and a random mix of lava pits (sometimes fenced with 2-high glass), hay floor cells, cactus (on sand),
// a stone platform (sometimes high enough to die falling from) and stone posts. Every room has at least two dangers (lava cells + cactus).
// Each bot gets one random building material and a random count. Dig times were measured by hand on the real server.
const DIG_TICKS = {dirt: 15, sand: 15, hay_block: 15, gravel: 18, glass: 9, cactus: 12, oak_planks: 60, white_wool: 24};   // game ticks by hand; anything else cannot be dug
const FALLS = new Set(['sand', 'gravel']);
const RED_MATS = ['dirt', 'sand', 'gravel', 'oak_planks', 'white_wool'], BLUE_MATS = ['hay_block', 'dirt', 'oak_planks'];
const MATS = [...new Set([...RED_MATS, ...BLUE_MATS])];
const MIN_DANGERS = 2;

module.exports = function ({W, HEIGHT}) {
  const rint = (a, b) => a + Math.floor(Math.random() * (b - a + 1)), pick = (a) => a[Math.floor(Math.random() * a.length)];
  const idx = (ix, iy, iz) => (iy * W + iz) * W + ix;

  function generate() {
    let g;
    for (let k = 0; k < 100; k++) { g = draw(); if ((g.feat.lava || 0) + (g.feat.cactus || 0) >= MIN_DANGERS) return g; }
    return g;
  }
  function draw() {
    const s = pick([5, 7, 9]), o = (W - s) / 2, inner = (ix, iz) => ix >= o && ix < o + s && iz >= o && iz < o + s;
    const cells = new Map();   // grid index -> [ix, iy, iz, block name] ('lava' for lava); missing = air
    const set = (ix, iy, iz, name) => cells.set(idx(ix, iy, iz), [ix, iy, iz, name]);
    const get = (ix, iy, iz) => { const c = cells.get(idx(ix, iy, iz)); return c ? c[3] : null; };
    for (let iz = 0; iz < W; iz++) for (let ix = 0; ix < W; ix++) {
      if (!inner(ix, iz)) { for (let iy = 0; iy < HEIGHT; iy++) set(ix, iy, iz, 'stone'); continue; }   // outside the room: solid
      set(ix, 0, iz, 'stone'); }
    const busy = new Set();   // inner floor cells already used by a feature (and cells a cactus needs free beside it)
    const freeCells = () => { const f = []; for (let iz = o; iz < o + s; iz++) for (let ix = o; ix < o + s; ix++) if (!busy.has(iz * W + ix)) f.push([ix, iz]); return f; };
    const take = () => { const f = freeCells(); if (!f.length) return null; const c = pick(f); busy.add(c[1] * W + c[0]); return c; };
    const near = (ix, iz) => [[1, 0], [-1, 0], [0, 1], [0, -1]].map(([dx, dz]) => [ix + dx, iz + dz]).filter(([x, z]) => inner(x, z));
    const feat = {};
    // platform first (it takes a block of cells at one side): 3 to 28 blocks high
    if (Math.random() < 0.35) { const w = rint(1, Math.min(3, s - 2)), d = rint(1, Math.min(3, s - 2)), h = rint(3, 28), x0 = Math.random() < 0.5 ? o : o + s - w, z0 = rint(o, o + s - d);
      for (let x = x0; x < x0 + w; x++) for (let z = z0; z < z0 + d; z++) { busy.add(z * W + x); for (let iy = 1; iy <= h; iy++) set(x, iy, z, 'stone'); }
      feat.platform = {x0, z0, w, d, h}; }
    for (let n = rint(0, 2); n-- > 0;) { const c = take(); if (!c) break; set(c[0], 0, c[1], 'lava'); feat.lava = (feat.lava || 0) + 1;
      if (Math.random() < 0.4) for (const [x, z] of near(...c)) if (!busy.has(z * W + x)) { busy.add(z * W + x); set(x, 1, z, 'glass'); set(x, 2, z, 'glass'); feat.glass = 1; } }
    for (let n = rint(0, 3); n-- > 0;) { const c = take(); if (!c) break; set(c[0], 0, c[1], 'hay_block'); feat.hay = (feat.hay || 0) + 1; }
    for (let n = rint(0, 2); n-- > 0;) { const c = take(); if (!c) break;   // cactus needs sand under it and free cells beside it (or it breaks)
      if (near(...c).some(([x, z]) => busy.has(z * W + x))) continue; const h = rint(1, 3);
      set(c[0], 0, c[1], 'sand'); for (let iy = 1; iy <= h; iy++) set(c[0], iy, c[1], 'cactus'); for (const [x, z] of near(...c)) busy.add(z * W + x); feat.cactus = (feat.cactus || 0) + 1; }
    for (let n = rint(0, 2); n-- > 0;) { const c = take(); if (!c) break; const h = rint(1, 4); for (let iy = 1; iy <= h; iy++) set(c[0], iy, c[1], 'stone'); feat.posts = (feat.posts || 0) + 1; }
    // spawns: a floor cell that is safe to stand on (stone or hay under, two free cells above, no lava or cactus beside)
    const ok = (ix, iz) => inner(ix, iz) && ['stone', 'hay_block'].includes(get(ix, 0, iz)) && !get(ix, 1, iz) && !get(ix, 2, iz) &&
      !near(ix, iz).some(([x, z]) => get(x, 0, z) === 'lava' || get(x, 1, z) === 'cactus');
    const spots = []; for (let iz = o; iz < o + s; iz++) for (let ix = o; ix < o + s; ix++) if (ok(ix, iz)) spots.push([ix, 1, iz]);
    for (let k = spots.length - 1; k > 0; k--) { const r = Math.floor(Math.random() * (k + 1)); [spots[k], spots[r]] = [spots[r], spots[k]]; }
    const spawns = spots.slice(0, 2);
    if (feat.platform && Math.random() < 0.3) { const p = feat.platform; spawns[0] = [p.x0 + rint(0, p.w - 1), p.h + 1, p.z0 + rint(0, p.d - 1)]; }   // Red starts on the platform
    // Red: no blocks in 20% of games, otherwise 4-64. Blue: always 8-32.
    const items = [{mat: pick(RED_MATS), n: Math.random() < 0.2 ? 0 : rint(4, 64)}, {mat: pick(BLUE_MATS), n: rint(8, 32)}];
    return {s, o, cells: [...cells.values()], spawns, items, feat};
  }
  return {generate, DIG_TICKS, FALLS, MATS};
};
