'use strict';
// Tag 1 vs 1 on the REAL Minecraft server: same protocol as tag_env.js (init / step over JSON lines), one arena.
// The server does the game (movement of the two real clients, the Speed effect, the hit). This file only
//   1. builds the room that tag_env.js's reset() laid out (floor, 2-high walls, a barrier ceiling at y + 3),
//   2. keeps tag_env.js's arena object as a MIRROR of the real state, so the very same features() builds the observations,
//   3. turns each bot's action into real inputs (look, keys, attack),
//   4. ends the game: the tagger wins when the runner's health drops after the tagger's attack (a real hit), the runner when time runs out.
// Seat 0 = Bot01 (tagger), seat 1 = Bot02 (runner). Only the full-information version without blocks (CFG.full = 1, wool = 0) is supported.
// usage: driven by play.py --real and replay_in_minecraft.py (RCON_PASSWORD in the environment)
const readline = require('readline');
const mineflayer = require('mineflayer');
const {Rcon} = require('rcon-client');
const {Vec3} = require('vec3');
const E = require('./tag_env.js');
const {CFG, NMAX, MOVES, TURNS, wrap} = E;
const CX = +(process.env.T_X || 8000), CZ = +(process.env.T_Z || 0), Y = +(process.env.T_Y || -60), PORT = +(process.env.T_PORT || 25566), RPORT = +(process.env.T_RCON || 25576);
const SET = process.env.T_SET || '';   // filming set (looks only; full normal-friction blocks, same collision shape): see THEMES
// Sets with a tag / playtime feel. floor: room floor; box: inner blocks [lower, upper] (a list of pairs = alternated per cell); edge: room wall;
// ground/ring: outside; deco: the scenery function; time: time of day. All room blocks are full, normal-friction blocks (same collision as training).
const pick = (arr, ix, iz) => arr[Math.abs((ix * 73856093) ^ (iz * 19349663)) % arr.length];   // fixed per-cell choice
const THEMES = {
  // outdoor tag court on a car park (after a real chase-tag pop-up court): checkered mats, plank-topped obstacles, a knee-high wooden curb (invisible barrier above it)
  o_lotw: {lot: true, floorAt: (ix, iz) => (((ix >> 1) + (iz >> 1)) % 2 ? 'black_concrete' : 'gray_concrete'), box: [['light_gray_concrete', 'white_concrete']], edge: ['white_concrete', 'barrier'], time: 6000},
  o_lotb: {lot: true, floorAt: (ix, iz) => ((ix + iz) % 2 ? 'black_concrete' : 'gray_concrete'), box: [['light_gray_concrete', 'light_blue_concrete']], edge: ['blue_concrete', 'barrier'], time: 6000},
  o_loty: {lot: true, floorAt: (ix, iz) => ((ix + iz) % 2 ? 'black_concrete' : 'gray_concrete'), box: [['iron_block', 'yellow_concrete']], edge: ['yellow_concrete', 'barrier'], time: 6000},
  o_lot: {lot: true, floorAt: (ix, iz) => ((ix + iz) % 2 ? 'black_concrete' : 'gray_concrete'), box: [['smooth_stone', 'birch_planks']], edge: ['birch_planks', 'barrier'], time: 6000},
  // indoor sets (built in the sky of the normal world): a closed hall around the court, lit by its own lamps
  i_warehouse: {line: 'yellow_concrete', indoor: 'warehouse', floorAt: (ix, iz) => (ix === 0 || iz === 0 || ix === 17 || iz === 17 ? 'yellow_concrete' : 'smooth_stone'),
    box: [['barrel[facing=up]', 'barrel[facing=up]'], ['stripped_spruce_wood', 'spruce_planks']], edge: ['gray_concrete', 'yellow_concrete'], time: 6000},
  i_lab: {line: 'light_blue_concrete', indoor: 'lab', floorAt: (ix, iz) => (ix % 3 === 0 || iz % 3 === 0 ? 'light_gray_concrete' : 'white_concrete'),
    box: [['white_concrete', 'sea_lantern'], ['iron_block', 'white_concrete']], edge: ['light_gray_concrete', 'light_blue_stained_glass'], time: 6000},
  i_labw: {indoor: 'lab', ring: 'yellow_concrete', ped: ['yellow_concrete', 'white_concrete'], floorAt: (ix, iz) => (ix % 3 === 0 || iz % 3 === 0 ? 'yellow_concrete' : 'white_concrete'),
    box: [['white_concrete', 'sea_lantern'], ['yellow_concrete', 'white_concrete']], edge: ['yellow_concrete', 'light_blue_stained_glass'], time: 6000},   // lab, warm: yellow accents
  i_labp: {indoor: 'lab', ring: 'lime_concrete', ped: ['lime_concrete', 'yellow_concrete', 'light_blue_concrete'], floorAt: (ix, iz) => (ix % 3 === 0 || iz % 3 === 0 ? 'light_blue_concrete' : 'white_concrete'),
    box: [['yellow_concrete', 'yellow_concrete'], ['lime_concrete', 'lime_concrete']], edge: ['light_blue_concrete', 'light_blue_stained_glass'], time: 6000},   // lab, playful: several light colours
  i_library: {line: 'yellow_wool', indoor: 'library', floorAt: (ix, iz) => ((ix + iz) % 2 ? 'dark_oak_planks' : 'spruce_planks'),
    box: [['bookshelf', 'bookshelf'], ['chiseled_bookshelf', 'bookshelf']], edge: ['dark_oak_planks', 'bookshelf'], time: 6000},
  i_barn: {line: 'white_concrete', indoor: 'barn', floorAt: (ix, iz) => pick(['spruce_planks', 'spruce_planks', 'stripped_spruce_wood'], ix, iz),
    box: [['hay_block', 'hay_block'], ['barrel[facing=up]', 'hay_block']], edge: ['stripped_oak_wood', 'oak_planks'], time: 6000},
  i_castle: {line: 'white_concrete', indoor: 'castle', floorAt: (ix, iz) => ((ix + iz) % 2 ? 'polished_andesite' : 'stone_bricks'),
    box: [['chiseled_stone_bricks', 'stone_bricks'], ['stone_bricks', 'chiseled_stone_bricks']], edge: ['polished_andesite', 'stone_bricks'], time: 6000},
  i_aquarium: {line: 'white_concrete', indoor: 'aquarium', floorAt: (ix, iz) => ((ix + iz) % 2 ? 'prismarine_bricks' : 'dark_prismarine'),
    box: [['prismarine', 'sea_lantern'], ['prismarine_bricks', 'prismarine']], edge: ['dark_prismarine', 'prismarine_bricks'], time: 6000},
  // no-grass natural sites. Floors keep normal friction and full height (no ice, soul sand, mud, honey or paths), so the game plays as trained
  n_badlands: {line: 'white_terracotta', nat: true, floorAt: (ix, iz) => pick(['orange_terracotta', 'terracotta', 'red_terracotta', 'orange_terracotta', 'white_terracotta'], Math.floor(ix / 2), Math.floor(iz / 2)),
    box: [['red_sandstone', 'chiseled_red_sandstone'], ['cut_red_sandstone', 'red_sandstone']], edge: ['smooth_red_sandstone', 'cut_red_sandstone'], inner: ['dead_bush'], innerP: 0.05, ground: 'red_sand', ring: 'terracotta', time: 6000},
  n_desert: {nat: true, floorAt: (ix, iz) => ((ix + iz) % 2 ? 'smooth_sandstone' : 'cut_sandstone'), box: [['hay_block', 'hay_block'], ['sandstone', 'chiseled_sandstone']],
    edge: ['sandstone', 'cut_sandstone'], ground: 'sand', ring: 'smooth_sandstone', time: 6000},
  n_snowvil: {line: 'light_blue_concrete', nat: true, floorAt: (ix, iz) => (ix % 6 === 0 || iz % 6 === 0 ? 'spruce_planks' : 'snow_block'), box: [['spruce_log', 'spruce_leaves[persistent=true]'], ['snow_block', 'carved_pumpkin[facing=south]']],
    edge: ['stripped_spruce_wood', 'spruce_planks'], ground: 'snow_block', ring: 'spruce_planks', time: 6000},
  n_icespike: {nat: true, floorAt: (ix, iz) => pick(['snow_block', 'snow_block', 'white_concrete_powder'], ix, iz), box: [['packed_ice', 'blue_ice'], ['blue_ice', 'packed_ice']],
    edge: ['packed_ice', 'snow_block'], ground: 'snow_block', ring: 'packed_ice', time: 6000},
  n_mushroom: {nat: true, floorAt: () => 'mycelium', box: [['mushroom_stem', 'red_mushroom_block'], ['mushroom_stem', 'brown_mushroom_block']], edge: ['mushroom_stem', 'brown_mushroom_block'],
    inner: ['red_mushroom', 'brown_mushroom'], innerP: 0.06, ground: 'mycelium', ring: 'mushroom_stem', time: 6000},
  n_beach: {nat: true, floorAt: (ix, iz) => (iz % 3 === 0 ? 'stripped_birch_wood' : 'birch_planks'), box: [['sandstone', 'chiseled_sandstone'], ['cut_sandstone', 'sandstone']],
    edge: ['smooth_sandstone', 'cut_sandstone'], ground: 'sand', ring: 'smooth_sandstone', time: 6000},
  // natural sites (normal world): the court sits in a real biome; only a small clearing around it is touched
  n_cherry: {nat: true, floorAt: (ix, iz) => pick(['grass_block', 'grass_block', 'grass_block', 'moss_block'], ix, iz), box: [['cherry_log', 'cherry_leaves[persistent=true]']],
    edge: ['mossy_stone_bricks', 'cherry_leaves[persistent=true]'], inner: ['pink_petals[flower_amount=4]', 'pink_petals[flower_amount=2,facing=east]', 'pink_petals[flower_amount=3,facing=south]', 'short_grass'], innerP: 0.22, ground: 'grass_block', ring: 'moss_block', time: 6000},
  n_meadow: {nat: true, floorAt: () => 'grass_block', box: [['hay_block', 'hay_block'], ['oak_log', 'oak_leaves[persistent=true]']], edge: ['stripped_oak_wood', 'oak_leaves[persistent=true]'],
    inner: ['short_grass', 'cornflower', 'allium', 'short_grass', 'oxeye_daisy', 'dandelion'], innerP: 0.2, ground: 'grass_block', ring: 'coarse_dirt', time: 6000},
  n_flower: {nat: true, floorAt: (ix, iz) => pick(['grass_block', 'grass_block', 'moss_block'], ix, iz), box: [['birch_log', 'flowering_azalea_leaves[persistent=true]']], edge: ['mossy_cobblestone', 'azalea_leaves[persistent=true]'],
    inner: ['poppy', 'allium', 'azure_bluet', 'red_tulip', 'orange_tulip', 'white_tulip', 'pink_tulip', 'oxeye_daisy', 'cornflower', 'lily_of_the_valley'], innerP: 0.25, ground: 'grass_block', ring: 'moss_block', time: 6000},
  n_village: {nat: true, floorAt: (ix, iz) => pick(['stone_bricks', 'stone_bricks', 'cracked_stone_bricks', 'mossy_stone_bricks', 'andesite', 'polished_andesite'], ix, iz),
    box: [['hay_block', 'hay_block'], ['barrel[facing=up]', 'barrel[facing=up]']], edge: ['cobblestone', 'mossy_cobblestone'], ground: 'grass_block', ring: 'gravel', time: 6000},
  n_grove: {nat: true, floorAt: () => 'snow_block', box: [['spruce_log', 'spruce_leaves[persistent=true]'], ['snow_block', 'carved_pumpkin[facing=south]']], edge: ['spruce_planks', 'stripped_spruce_wood'],
    ground: 'snow_block', ring: 'spruce_planks', time: 6000},
  n_savanna: {nat: true, floorAt: () => 'grass_block', box: [['acacia_log', 'acacia_leaves[persistent=true]']], edge: ['acacia_planks', 'stripped_acacia_wood'],
    inner: ['short_grass', 'short_grass', 'fern'], innerP: 0.2, ground: 'grass_block', ring: 'coarse_dirt', time: 6000},
  cherry: {floorAt: (ix, iz) => pick(['grass_block', 'grass_block', 'grass_block', 'moss_block'], ix, iz), box: [['cherry_log', 'cherry_leaves[persistent=true]']],
    edge: ['mossy_stone_bricks', 'cherry_leaves[persistent=true]'], inner: ['pink_petals[flower_amount=4]', 'pink_petals[flower_amount=2,facing=east]', 'pink_petals[flower_amount=3,facing=south]', 'short_grass'], innerP: 0.22,
    ground: 'grass_block', ring: 'moss_block', deco: 'cherry', time: 6000},
  village: {floorAt: (ix, iz) => pick(['stone_bricks', 'stone_bricks', 'cracked_stone_bricks', 'mossy_stone_bricks', 'andesite', 'polished_andesite'], ix, iz),
    box: [['hay_block', 'hay_block'], ['barrel[facing=up]', 'barrel[facing=up]'], ['oak_log', 'oak_planks']], edge: ['cobblestone', 'mossy_cobblestone'],
    ground: 'grass_block', ring: 'gravel', deco: 'village', time: 11800},
  forest: {floorAt: (ix, iz) => pick(['grass_block', 'grass_block', 'grass_block', 'moss_block', 'coarse_dirt', 'rooted_dirt'], ix, iz),
    box: [['oak_log', 'azalea_leaves[persistent=true]'], ['mossy_cobblestone', 'flowering_azalea_leaves[persistent=true]']], edge: ['mossy_cobblestone', 'oak_leaves[persistent=true]'],
    inner: ['short_grass', 'fern', 'short_grass', 'dandelion', 'brown_mushroom', 'cornflower'], innerP: 0.18, ground: 'grass_block', ring: 'moss_block', deco: 'forest', time: 6000},
  playground: {floorAt: (ix, iz) => ((Math.floor(ix / 3) + Math.floor(iz / 3)) % 2 ? 'lime_concrete' : 'green_concrete'), hop: true,
    box: [['yellow_concrete', 'light_blue_concrete'], ['light_blue_concrete', 'yellow_concrete']], edge: ['white_concrete', 'light_blue_concrete'],
    ground: 'grass_block', ring: 'sand', deco: 'park', time: 6000},
  winter: {floorAt: (ix, iz) => 'snow_block', box: [['spruce_log', 'spruce_leaves[persistent=true]'], ['snow_block', 'carved_pumpkin[facing=south]']], edge: ['spruce_planks', 'stripped_spruce_wood'],
    ground: 'snow_block', ring: 'spruce_planks', deco: 'winter', time: 6000},
  beach: {floorAt: (ix, iz) => (iz % 4 === 0 ? 'stripped_birch_wood' : 'birch_planks'), box: [['sandstone', 'chiseled_sandstone'], ['cut_sandstone', 'sandstone']], edge: ['smooth_sandstone', 'cut_sandstone'],
    ground: 'sand', ring: 'sand', deco: 'beach', time: 12300},
};
const TH = THEMES[SET];
const OPEN = process.env.T_OPEN === '1';   // looks only: the edge becomes invisible barrier (same collision) and a painted line on the floor marks it
const FLOOR = process.env.T_FLOOR || 'smooth_stone', EDGE = OPEN ? ['barrier', 'barrier'] : TH ? TH.edge : [process.env.T_EDGE || 'stone_bricks', process.env.T_EDGE || 'stone_bricks'];   // EDGE = [lower, upper]
const wallAt = (ix, iz, l) => process.env.T_WALL || (TH ? TH.box[(ix + iz) % TH.box.length][l] : 'stone_bricks');
let dressed = false;
const MSPEED = require('minecraft-data')('1.21.4').attributesByName.movementSpeed.resource;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let rcon, A, bots = [], yaw = [], nextT = 0, lag = [], lastHit = -99, hp = 20;
const R = (c) => rcon.send(c);
const NAMES = process.env.T_NAMES ? process.env.T_NAMES.split(',') : null;   // e.g. Chaser,Evader: the name tag over each head shows the role
const name = (j) => (NAMES ? NAMES[j] : 'Bot' + String(j + 1).padStart(2, '0'));

async function connect() {
  rcon = await Rcon.connect({host: '127.0.0.1', port: RPORT, password: process.env.RCON_PASSWORD});
  for (let j = 0; j < NMAX; j++) { const b = mineflayer.createBot({host: '127.0.0.1', port: PORT, username: name(j), version: '1.21.4', viewDistance: 'tiny'});
    await new Promise((r) => b.once('spawn', r)); bots.push(b); yaw.push(0); b.on('error', () => {}); await sleep(150); }
  bots[1].on('health', () => { const h = bots[1].health;   // the runner was hit: a tag if the tagger attacked in the last 0.3 s
    if (A && !A.over && h < hp - 1e-6 && A.tick - lastHit <= 6) finish(true); hp = h; });
}

async function build() {
  const H = A.H, x0 = CX - H - 1, x1 = CX + H, z0 = CZ - H - 1, z1 = CZ + H;   // edge ring = the cells just outside the room
  const cmds = [`forceload add ${x0 - 20} ${z0 - 20} ${x1 + 20} ${z1 + 20}`, 'gamerule naturalRegeneration false', 'gamerule doImmediateRespawn true', 'gamerule showDeathMessages false', 'gamerule doDaylightCycle false',
    'difficulty peaceful', 'time set 6000', 'weather clear', `kill @e[type=!player,x=${x0 - 4},y=${Y - 5},z=${z0 - 4},dx=${x1 - x0 + 8},dy=20,dz=${z1 - z0 + 8}]`,
    TH ? `fill ${x0} ${Y} ${z0} ${x1} ${Y + 4} ${z1} air` : `fill ${x0 - 8} ${Y} ${z0 - 8} ${x1 + 8} ${Y + 4} ${z1 + 8} air`,   // wider than the room: clears walls left by an earlier, larger room (the garden clears its own, larger area once)
    `fill ${x0} ${Y - 1} ${z0} ${x1} ${Y - 1} ${z1} ${FLOOR}`,
    ...[0, 1].flatMap((l) => [`fill ${x0} ${Y + l} ${z0} ${x1} ${Y + l} ${z0} ${EDGE[l]}`, `fill ${x0} ${Y + l} ${z1} ${x1} ${Y + l} ${z1} ${EDGE[l]}`, `fill ${x0} ${Y + l} ${z0} ${x0} ${Y + l} ${z1} ${EDGE[l]}`, `fill ${x1} ${Y + l} ${z0} ${x1} ${Y + l} ${z1} ${EDGE[l]}`]),
    `fill ${x0} ${Y + 2} ${z0} ${x1} ${Y + 2} ${z0} barrier`, `fill ${x0} ${Y + 2} ${z1} ${x1} ${Y + 2} ${z1} barrier`, `fill ${x0} ${Y + 2} ${z0} ${x0} ${Y + 2} ${z1} barrier`, `fill ${x1} ${Y + 2} ${z0} ${x1} ${Y + 2} ${z1} barrier`,
    `fill ${x0} ${Y + 3} ${z0} ${x1} ${Y + 3} ${z1} barrier`];
  for (let iz = 0; iz < A.W; iz++) for (let ix = 0; ix < A.W; ix++) if (A.g[iz * A.W + ix]) { const x = CX + ix - H, z = CZ + iz - H; cmds.push(`setblock ${x} ${Y} ${z} ${wallAt(ix, iz, 0)}`, `setblock ${x} ${Y + 1} ${z} ${wallAt(ix, iz, 1)}`); }
  if (TH) for (let iz = 0; iz < A.W; iz++) for (let ix = 0; ix < A.W; ix++) { const x = CX + ix - H, z = CZ + iz - H, k = Math.abs((ix * 2654435761) ^ (iz * 40503)) % 1000;
    let f = TH.floorAt(ix, iz); if (TH.hop && ix >= 2 && ix <= 3 && iz >= 3 && iz <= 14 && (iz % 3 !== 2)) f = 'white_concrete';   // a hopscotch track
    cmds.push(`setblock ${x} ${Y - 1} ${z} ${f}`);
    if (TH.inner && !A.g[iz * A.W + ix] && k < TH.innerP * 1000) cmds.push(`setblock ${x} ${Y} ${z} ${TH.inner[k % TH.inner.length]}`); }   // plants without collision: the game is unchanged
  for (let j = 0; j < NMAX; j++) { const n = name(j), e = A.bots[j].entity;
    cmds.push(`gamemode survival ${n}`, `clear ${n}`, `effect clear ${n}`, `tp ${n} ${(CX + e.position.x).toFixed(2)} ${Y} ${(CZ + e.position.z).toFixed(2)} ${(180 - e.yaw * 180 / Math.PI).toFixed(1)} 0`); }
  if (NAMES) cmds.push(...[0, 1].flatMap((j) => [`team add t${j}`, `team modify t${j} nametagVisibility never`, `team join t${j} ${name(j)}`]));   // roles are shown by the skins (C / E on chest and back), never by name tags; collision rule left at the default
  if (TH && dressed !== H) { cmds.splice(1, 0, ...dress(x0, x1, z0, z1)); dressed = H; }   // after the forceload (cmds[0]): fills fail in unloaded chunks
  if (OPEN) cmds.push(...[[x0, z0, x1, z0], [x0, z1, x1, z1], [x0, z0, x0, z1], [x1, z0, x1, z1]].map(([a, b, c2, d]) => `fill ${a} ${Y - 1} ${b} ${c2} ${Y - 1} ${d} ${(TH && TH.line) || 'white_concrete'}`));
  if (TH && TH.indoor) cmds.push(`fill ${x0 + 1} ${Y + 2} ${z0 + 1} ${x1 - 1} ${Y + 2} ${z1 - 1} light[level=15] replace air`);   // above head height inside the court
  if (TH) cmds.push(`time set ${TH.time}`);   // redone when the room size changes
  for (const c of cmds) await R(c);
  await sleep(700);
  for (let j = 0; j < NMAX; j++) { await R(`effect give ${name(j)} minecraft:instant_health 1 20 true`); await R(`effect give ${name(j)} minecraft:saturation infinite 0 true`); }
  if (CFG.rspeed) await R(`effect give ${name(1)} minecraft:speed infinite ${CFG.rspeed - 1} true`);   // Speed II = amplifier 1
  await sleep(900);
  for (let j = 0; j < NMAX; j++) { const b = bots[j]; b.clearControlStates(); yaw[j] = A.bots[j].entity.yaw; await b.look(yaw[j], 0, true); }
  hp = bots[1].health; lastHit = -99; lag = []; sync(); nextT = Date.now() + 100;
}

function lot(x0, x1, z0, z1, c, F, B, rnd) {   // a car park around the court. Kept to white / grey / black so the red tagger and cyan runner are the only strong colours
  const K = 30, X0 = x0 - K, X1 = x1 + K, Z0 = z0 - K, Z1 = z1 + K, cx = Math.round((x0 + x1) / 2);
  c.push('gamerule doTileDrops false', 'gamerule doMobSpawning false');
  for (let y = Y; y <= Y + 24; y += 4) F(X0, y, Z0, X1, Math.min(y + 3, Y + 24), Z1, 'air');   // fills are capped at 32768 blocks
  F(X0, Y - 3, Z0, X1, Y - 2, Z1, 'stone'); F(X0, Y - 1, Z0, X1, Y - 1, Z1, 'gray_concrete_powder');
  F(x0 - 3, Y - 1, z0 - 3, x1 + 3, Y - 1, z1 + 3, 'light_gray_concrete');   // a pale apron around the mats
  const cols = [['white_concrete', 'smooth_quartz_slab'], ['light_gray_concrete', 'smooth_stone_slab'], ['gray_concrete', 'polished_andesite_slab'], ['black_concrete', 'polished_deepslate_slab']];
  const car = (x, z, alongX) => { const [body, slab] = cols[Math.floor(rnd() * cols.length)];   // 2 x 4 body, glass cabin in the middle, bonnet and boot as slabs
    const cells = alongX ? [[0, 0], [1, 0], [2, 0], [3, 0], [0, 1], [1, 1], [2, 1], [3, 1]] : [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [1, 2], [1, 3]];
    for (const [a, b] of cells) { B(x + a, Y, z + b, body); const mid = alongX ? a === 1 || a === 2 : b === 1 || b === 2; B(x + a, Y + 1, z + b, mid ? 'black_stained_glass' : slab); }
    for (const [a, b] of cells) { const mid = alongX ? a === 1 || a === 2 : b === 1 || b === 2; if (mid) B(x + a, Y + 2, z + b, slab); } };
  for (const zr of [z0 - 10, z0 - 16]) for (let x = X0 + 13; x < X1 - 13; x += 4) { F(x, Y - 1, zr, x, Y - 1, zr + 4, 'white_concrete'); if (rnd() < 0.6) car(x + 1, zr, false); }   // bays behind the court
  for (const xr of [x0 - 12, x1 + 8]) for (let z = z0 - 4; z < z1 + 6; z += 4) { F(xr, Y - 1, z, xr + 4, Y - 1, z, 'white_concrete'); if (rnd() < 0.5) car(xr, z + 1, true); }   // bays at the sides
  for (let x = x0 - 4; x <= x1 + 4; x += 3) F(x, Y, z0 - 6, x + 1, Y, z0 - 6, 'smooth_stone');   // low concrete kerb blocks between the court and the cars
  const mz = Z0 + 2; F(X0 + 4, Y, mz, X1 - 4, Y + 12, mz + 8, 'white_concrete'); F(X0 + 5, Y, mz + 8, X1 - 5, Y + 4, mz + 8, 'light_gray_stained_glass');   // the mall: white front, glass shop windows
  for (let x = X0 + 5; x < X1 - 4; x += 6) F(x, Y, mz + 8, x, Y + 4, mz + 8, 'light_gray_concrete');   // window mullions
  F(X0 + 4, Y + 5, mz + 9, X1 - 4, Y + 5, mz + 10, 'smooth_stone_slab[type=top]'); F(X0 + 4, Y + 13, mz, X1 - 4, Y + 13, mz + 8, 'light_gray_concrete');   // canopy, roof edge
  for (const side of [0, 1]) { const bx0 = side ? X1 - 9 : X0 + 1, bx1 = side ? X1 - 1 : X0 + 9, fx = side ? bx0 : bx1;   // low white buildings at both sides close the view
    F(bx0, Y, Z0 + 12, bx1, Y + 9, Z1 - 8, 'white_concrete'); F(bx0, Y + 10, Z0 + 12, bx1, Y + 10, Z1 - 8, 'light_gray_concrete');
    for (const y of [Y + 1, Y + 5]) for (let z = Z0 + 14; z < Z1 - 10; z += 4) F(fx, y, z, fx, y + 2, z + 2, 'light_gray_stained_glass'); }
  for (let x = X0 + 18; x < X1 - 14; x += 12) for (const z of [z1 + 10]) { F(x, Y, z, x, Y + 7, z, 'light_gray_concrete'); F(x - 1, Y + 8, z, x + 1, Y + 8, z, 'smooth_stone_slab'); }   // lamp posts
  for (const [x, z] of [[x0 - 16, z0 - 2], [x1 + 16, z0 - 2], [x0 - 16, z1 + 4], [x1 + 16, z1 + 4]]) { F(x - 1, Y, z - 1, x + 1, Y, z + 1, 'smooth_stone'); B(x, Y, z, 'coarse_dirt'); c.push(`place feature minecraft:birch ${x} ${Y + 1} ${z}`); }   // planters with trees
  return c;
}
function indoor(x0, x1, z0, z1, c, F, B, rnd) {   // a closed hall, 9 blocks of margin around the court edge, 11 high; the court itself is built afterwards
  const K = 9, X0 = x0 - K, X1 = x1 + K, Z0 = z0 - K, Z1 = z1 + K, T = Y + 11, cx = Math.round((x0 + x1) / 2), cz = Math.round((z0 + z1) / 2), kind = TH.indoor;
  const S = {warehouse: ['light_gray_concrete', 'polished_andesite', 'smooth_stone', 'sea_lantern', 'gray_concrete'], lab: ['smooth_quartz', 'white_concrete', 'white_concrete', 'sea_lantern', 'light_gray_concrete'],
    library: ['bookshelf', 'dark_oak_planks', 'dark_oak_planks', 'shroomlight', 'dark_oak_log'], barn: ['oak_planks', 'spruce_planks', 'spruce_planks', 'shroomlight', 'spruce_log'],
    castle: ['stone_bricks', 'polished_andesite', 'stone_bricks', 'glowstone', 'chiseled_stone_bricks'], aquarium: ['dark_prismarine', 'prismarine_bricks', 'dark_prismarine', 'sea_lantern', 'prismarine_bricks']}[kind];
  const [WALL, FLR, CEIL, LAMP, POST] = S;
  c.push('gamerule doTileDrops false', 'gamerule doMobSpawning false');
  F(X0 - 1, Y - 2, Z0 - 1, X1 + 1, T + 1, Z1 + 1, 'air'); F(X0, Y - 2, Z0, X1, T, Z1, WALL); F(X0 + 1, Y, Z0 + 1, X1 - 1, T - 1, Z1 - 1, 'air');
  F(X0 + 1, Y - 1, Z0 + 1, X1 - 1, Y - 1, Z1 - 1, FLR); F(X0 + 1, T, Z0 + 1, X1 - 1, T, Z1 - 1, CEIL);
  for (let x = X0 + 4; x < X1 - 2; x += 6) for (let z = Z0 + 4; z < Z1 - 2; z += 6) B(x, T, z, LAMP);   // ceiling lights
  for (const x of [X0 + 1, X1 - 1]) for (const z of [Z0 + 1, Z1 - 1]) F(x, Y, z, x, T - 1, z, POST);   // corner posts
  for (let x = X0 + 6; x < X1 - 3; x += 7) { F(x, Y, Z0 + 1, x, T - 1, Z0 + 1, POST); F(x, Y, Z1 - 1, x, T - 1, Z1 - 1, POST); }
  for (let z = Z0 + 6; z < Z1 - 3; z += 7) { F(X0 + 1, Y, z, X0 + 1, T - 1, z, POST); F(X1 - 1, Y, z, X1 - 1, T - 1, z, POST); }
  const hang = (x, z, n, lamp) => { F(x, T - n, z, x, T - 1, z, 'chain'); B(x, T - n - 1, z, lamp || 'lantern[hanging=true]'); };
  const win = (blk) => { for (let x = X0 + 3; x < X1 - 3; x += 7) { F(x, Y + 5, Z0, x + 2, Y + 8, Z0, blk); } for (let z = Z0 + 3; z < Z1 - 3; z += 7) { F(X0, Y + 5, z, X0, Y + 8, z + 2, blk); F(X1, Y + 5, z, X1, Y + 8, z + 2, blk); } };
  const stack = (x, z, blks, h) => { for (let k = 0; k < h; k++) B(x, Y + k, z, blks[Math.floor(rnd() * blks.length)]); };
  const sideCells = (n) => { const out = []; for (let k = 0; k < n * 20 && out.length < n; k++) { const x = X0 + 2 + Math.floor(rnd() * (X1 - X0 - 3)), z = Z0 + 2 + Math.floor(rnd() * (Z1 - Z0 - 3));
    if (x >= x0 - 3 && x <= x1 + 3 && z >= z0 - 3 && z <= z1 + 3) continue; if (z > z1 + 3 && Math.abs(x - cx) < 6) continue; out.push([x, z]); } return out; };   // keep the camera side (south, centre) clear
  if (kind === 'warehouse') {
    win('glass'); F(x0 - 2, Y - 1, z0 - 2, x1 + 2, Y - 1, z1 + 2, 'yellow_concrete'); F(x0 - 1, Y - 1, z0 - 1, x1 + 1, Y - 1, z1 + 1, FLR);
    for (let x = X0 + 2; x <= X1 - 2; x++) { if ((x - X0) % 5 === 2) F(x, Y, Z0 + 2, x, Y + 7, Z0 + 3, 'blue_concrete'); else for (const y of [Y + 2, Y + 5]) F(x, y, Z0 + 2, x, y, Z0 + 3, 'orange_concrete');
      for (const y of [Y, Y + 3, Y + 6]) if ((x - X0) % 5 !== 2 && rnd() < 0.8) B(x, y, Z0 + 2 + Math.floor(rnd() * 2), ['barrel[facing=up]', 'chest[facing=south]', 'hay_block', 'spruce_planks', 'stripped_spruce_wood'][Math.floor(rnd() * 5)]); }
    for (const [x, z] of sideCells(26)) stack(x, z, ['barrel[facing=up]', 'spruce_planks', 'stripped_spruce_wood', 'hay_block'], 1 + Math.floor(rnd() * 3));
    for (let x = X0 + 4; x < X1 - 2; x += 6) for (let z = Z0 + 7; z < Z1 - 2; z += 6) hang(x + 3, z, 2);
  } else if (kind === 'lab') {
    win('light_blue_stained_glass'); F(x0 - 2, Y - 1, z0 - 2, x1 + 2, Y - 1, z1 + 2, TH.ring || 'light_blue_concrete'); F(x0 - 1, Y - 1, z0 - 1, x1 + 1, Y - 1, z1 + 1, FLR);
    for (let x = X0 + 3; x < X1 - 3; x += 5) { F(x, Y, Z0 + 2, x + 2, Y + 3, Z0 + 4, 'glass'); F(x + 1, Y, Z0 + 3, x + 1, Y + 2, Z0 + 3, 'water'); B(x + 1, Y + 3, Z0 + 3, 'sea_lantern'); c.push(`summon axolotl ${x + 1.5} ${Y + 1} ${Z0 + 3.5} {NoAI:1b,Variant:${Math.floor(rnd() * 4)}}`); }
    for (const [x, z] of sideCells(12)) { B(x, Y, z, TH.ped ? TH.ped[Math.floor(rnd() * TH.ped.length)] : 'iron_block'); B(x, Y + 1, z, rnd() < 0.5 ? 'daylight_detector' : 'end_rod'); }
    for (let z = Z0 + 6; z < Z1 - 2; z += 4) { F(X0 + 2, Y, z, X0 + 2, Y, z + 1, 'white_concrete'); B(X0 + 2, Y + 1, z, 'end_rod'); F(X1 - 2, Y, z, X1 - 2, Y, z + 1, 'white_concrete'); B(X1 - 2, Y + 1, z + 1, 'end_rod'); }
  } else if (kind === 'library') {
    for (let x = X0 + 3; x < X1 - 3; x += 7) F(x, Y + 3, Z0, x + 1, Y + 8, Z0, 'glass');
    F(X0 + 1, Y + 5, Z0 + 1, X1 - 1, Y + 5, Z0 + 3, 'dark_oak_slab[type=top]'); F(X0 + 1, Y + 6, Z0 + 4, X1 - 1, Y + 6, Z0 + 4, 'dark_oak_fence');   // a balcony on the far wall
    for (let x = x0 - 2; x <= x1 + 2; x++) for (const z of [z0 - 2, z1 + 2]) B(x, Y - 1, z, 'red_wool'); for (let z = z0 - 2; z <= z1 + 2; z++) for (const x of [x0 - 2, x1 + 2]) B(x, Y - 1, z, 'red_wool');
    for (const [x, z] of sideCells(8)) { B(x, Y, z, 'dark_oak_fence'); B(x, Y + 1, z, 'dark_oak_pressure_plate'); B(x + 1, Y, z, 'dark_oak_stairs[facing=west]'); B(x, Y + 1, z, rnd() < 0.5 ? 'lantern' : 'dark_oak_pressure_plate'); }
    for (const [x, z] of [[cx - 7, cz], [cx + 7, cz], [cx, cz - 7], [cx, cz + 7]]) { F(x, T - 3, z, x, T - 1, z, 'chain'); F(x - 1, T - 4, z, x + 1, T - 4, z, 'dark_oak_fence'); F(x, T - 4, z - 1, x, T - 4, z + 1, 'dark_oak_fence'); for (const [a, b] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) B(x + a, T - 5, z + b, 'lantern[hanging=true]'); }
    for (const [x, z] of sideCells(10)) stack(x, z, ['bookshelf', 'chiseled_bookshelf'], 2 + Math.floor(rnd() * 2));
  } else if (kind === 'barn') {
    for (let x = X0 + 4; x < X1 - 2; x += 5) F(x, T - 1, Z0 + 1, x, T - 1, Z1 - 1, 'spruce_log[axis=z]');   // roof beams
    F(X0 + 1, Y + 5, Z0 + 1, X1 - 1, Y + 5, Z0 + 4, 'spruce_slab[type=top]'); for (let x = X0 + 2; x < X1 - 1; x += 2) stack(x, Z0 + 2, ['hay_block'], 0), B(x, Y + 6, Z0 + 2, 'hay_block'), B(x + 1, Y + 6, Z0 + 3, 'hay_block');
    for (const side of [-1, 1]) { const xs = side < 0 ? X0 + 2 : X1 - 5; for (let z = Z0 + 7; z < Z1 - 4; z += 5) { F(xs, Y, z, xs + 3, Y, z, 'oak_fence'); F(side < 0 ? xs + 3 : xs, Y, z, side < 0 ? xs + 3 : xs, Y, z + 4, 'oak_fence');
      c.push(`summon ${['cow', 'horse', 'sheep', 'pig'][Math.floor(rnd() * 4)]} ${xs + 1.5} ${Y} ${z + 2.5} {NoAI:1b,Rotation:[${side < 0 ? 270 : 90}f,0f]}`); B(xs + 1, Y, z + 3, 'hay_block'); } }
    for (const [x, z] of sideCells(14)) stack(x, z, ['hay_block', 'barrel[facing=up]', 'composter'], 1 + Math.floor(rnd() * 2));
    for (let x = X0 + 7; x < X1 - 3; x += 8) for (let z = Z0 + 8; z < Z1 - 3; z += 8) hang(x, z, 3);
  } else if (kind === 'castle') {
    for (let k = 0; k < 500; k++) { const f = Math.floor(rnd() * 3), u = rnd(), y = Y + Math.floor(rnd() * 10);   // weathered bricks on the three visible walls
      const [x, z] = f === 0 ? [X0 + Math.floor(u * (X1 - X0)), Z0] : f === 1 ? [X0, Z0 + Math.floor(u * (Z1 - Z0))] : [X1, Z0 + Math.floor(u * (Z1 - Z0))]; B(x, y, z, rnd() < 0.5 ? 'cracked_stone_bricks' : 'mossy_stone_bricks'); }
    for (let x = X0 + 3; x < X1 - 3; x += 7) F(x + 1, Y + 4, Z0, x + 1, Y + 8, Z0, 'glass_pane');
    for (let x = X0 + 6; x < X1 - 3; x += 7) { B(x, Y + 6, Z0 + 2, 'red_wall_banner[facing=south]'); B(x + 2, Y + 3, Z0 + 2, 'wall_torch[facing=south]'); B(x - 2, Y + 3, Z0 + 2, 'wall_torch[facing=south]'); }
    for (let z = Z0 + 6; z < Z1 - 3; z += 7) { B(X0 + 2, Y + 6, z, 'blue_wall_banner[facing=east]'); B(X1 - 2, Y + 6, z, 'blue_wall_banner[facing=west]'); B(X0 + 2, Y + 3, z + 2, 'wall_torch[facing=east]'); B(X1 - 2, Y + 3, z + 2, 'wall_torch[facing=west]'); }
    F(cx - 1, Y, Z0 + 2, cx + 1, Y, Z0 + 4, 'polished_andesite'); B(cx, Y + 1, Z0 + 3, 'gold_block'); B(cx, Y + 2, Z0 + 2, 'gold_block'); B(cx - 1, Y + 1, Z0 + 3, 'quartz_stairs[facing=south]'); B(cx + 1, Y + 1, Z0 + 3, 'quartz_stairs[facing=south]');
    F(x0 - 2, Y - 1, z0 - 2, x1 + 2, Y - 1, z1 + 2, 'red_wool'); F(x0 - 1, Y - 1, z0 - 1, x1 + 1, Y - 1, z1 + 1, FLR);
    for (const [x, z] of [[cx - 7, cz], [cx + 7, cz], [cx, cz - 7], [cx, cz + 7]]) { F(x, T - 2, z, x, T - 1, z, 'chain'); for (const [a, b] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) B(x + a, T - 3, z + b, 'lantern[hanging=true]'); B(x, T - 3, z, 'iron_bars'); }
    for (const [x, z] of [[x0 - 4, z0 - 4], [x1 + 4, z0 - 4], [x0 - 4, z1 + 4], [x1 + 4, z1 + 4]]) { F(x, Y, z, x, T - 1, z, 'chiseled_stone_bricks'); }
  } else if (kind === 'aquarium') {   // the walls are tanks: shell, 2 blocks of water, a glass front
    F(X0 + 1, Y - 1, Z0 + 1, X1 - 1, T - 1, Z0 + 3, 'water'); F(X0 + 1, Y, Z0 + 4, X1 - 1, T - 1, Z0 + 4, 'glass');
    F(X0 + 1, Y - 1, Z0 + 4, X0 + 3, T - 1, Z1 - 1, 'water'); F(X0 + 4, Y, Z0 + 4, X0 + 4, T - 1, Z1 - 1, 'glass');
    F(X1 - 3, Y - 1, Z0 + 4, X1 - 1, T - 1, Z1 - 1, 'water'); F(X1 - 4, Y, Z0 + 4, X1 - 4, T - 1, Z1 - 1, 'glass');
    F(X0 + 1, Y - 2, Z0 + 1, X1 - 1, Y - 2, Z1 - 1, 'sand');
    for (let k = 0; k < 60; k++) { const side = k % 3, x = side === 0 ? X0 + 2 + Math.floor(rnd() * (X1 - X0 - 3)) : side === 1 ? X0 + 1 + Math.floor(rnd() * 3) : X1 - 1 - Math.floor(rnd() * 3), z = side === 0 ? Z0 + 1 + Math.floor(rnd() * 3) : Z0 + 4 + Math.floor(rnd() * (Z1 - Z0 - 5));
      if (rnd() < 0.5) { const h = 2 + Math.floor(rnd() * 6); for (let y = 0; y < h; y++) B(x, Y - 1 + y, z, y === h - 1 ? 'kelp' : 'kelp_plant'); } else B(x, Y - 1, z, ['tube_coral_block', 'brain_coral_block', 'fire_coral_block', 'horn_coral_block', 'bubble_coral_block'][Math.floor(rnd() * 5)]);
      if (k % 2 === 0) c.push(`summon tropical_fish ${x + 0.5} ${Y + 2 + Math.floor(rnd() * 6)} ${z + 0.5} {Variant:${Math.floor(rnd() * 117440512)},NoAI:1b,PersistenceRequired:1b}`); }
    for (let x = X0 + 4; x < X1 - 2; x += 6) for (let z = Z0 + 4; z < Z1 - 2; z += 6) B(x, T, z, 'sea_lantern');
    F(x0 - 2, Y - 1, z0 - 2, x1 + 2, Y - 1, z1 + 2, 'sea_lantern'); F(x0 - 1, Y - 1, z0 - 1, x1 + 1, Y - 1, z1 + 1, FLR);
  }
  c.push(`fill ${X0 + 1} ${Y} ${Z0 + 1} ${X1 - 1} ${T - 1} ${Z1 - 1} light[level=15] replace air`);   // invisible light everywhere: no dark corners or shade (the court is cleared again by the build)
  return c;
}
function dress(x0, x1, z0, z1) {   // looks only, outside the room: the scenery around the court (fixed layout, seeded). North (z0 side) faces the camera's back wall.
  let sd = 12345; const rnd = () => (sd = (sd * 16807) % 2147483647) / 2147483647, M = 16, c = [], cx = Math.round((x0 + x1) / 2), cz = Math.round((z0 + z1) / 2);
  const F = (a, b, cc, d, e, f, blk) => c.push(`fill ${a} ${b} ${cc} ${d} ${e} ${f} ${blk}`), B = (x, y, z, blk) => c.push(`setblock ${x} ${y} ${z} ${blk}`);
  if (TH.lot) return lot(x0, x1, z0, z1, c, F, B, rnd);
  if (TH.indoor) return indoor(x0, x1, z0, z1, c, F, B, rnd);
  if (TH.nat) {   // a clearing in the real landscape: air above, solid ground below, a path ring; everything further out is left as generated
    c.push('gamerule doTileDrops false'); F(x0 - 3, Y, z0 - 3, x1 + 3, Y + 14, z1 + 3, 'air'); F(x0 - 3, Y - 4, z0 - 3, x1 + 3, Y - 2, z1 + 3, 'dirt'); F(x0 - 3, Y - 1, z0 - 3, x1 + 3, Y - 1, z1 + 3, TH.ground);
    F(x0 - 2, Y - 1, z0 - 2, x1 + 2, Y - 1, z1 + 2, TH.ring); F(x0 - 1, Y - 1, z0 - 1, x1 + 1, Y - 1, z1 + 1, TH.ground);
    for (const [x, z] of [[x0 - 2, z0 - 2], [x1 + 2, z0 - 2], [x0 - 2, z1 + 2], [x1 + 2, z1 + 2]]) { F(x, Y, z, x, Y + 1, z, 'oak_fence'); B(x, Y + 2, z, 'lantern'); }
    return c;
  }
  c.push('gamerule doTileDrops false'); F(x0 - M, Y, z0 - M, x1 + M, Y + 6, z1 + M, 'air'); F(x0 - M, Y + 7, z0 - M, x1 + M, Y + 14, z1 + M, 'air');   // two fills: one fill is capped at 32768 blocks
  F(x0 - M, Y - 1, z0 - M, x1 + M, Y - 1, z1 + M, TH.ground); F(x0 - M, Y - 3, z0 - M, x1 + M, Y - 2, z1 + M, 'dirt');
  F(x0 - 2, Y - 1, z0 - 2, x1 + 2, Y - 1, z1 + 2, TH.ring); F(x0 - 1, Y - 1, z0 - 1, x1 + 1, Y - 1, z1 + 1, TH.ground);   // a ring around the court
  const flowers = (n) => { const fl = ['poppy', 'dandelion', 'cornflower', 'oxeye_daisy', 'azure_bluet', 'short_grass', 'short_grass', 'short_grass'];
    for (let k = 0; k < n; k++) { const x = Math.floor(x0 - M + rnd() * (x1 - x0 + 2 * M)), z = Math.floor(z0 - M + rnd() * (z1 - z0 + 2 * M));
      if (x >= x0 - 3 && x <= x1 + 3 && z >= z0 - 9 && z <= z1 + 3) continue; B(x, Y, z, fl[Math.floor(rnd() * fl.length)]); } };
  const trees = (kinds, n, rmin) => { for (let k = 0; k < n; k++) { const a = Math.PI * (0.15 + 0.7 * rnd()) + (rnd() < 0.5 ? 0 : Math.PI), r = 0.5 * (x1 - x0) + rmin + rnd() * 8;   // east and west sides, clear of the building
    c.push(`place feature minecraft:${kinds[Math.floor(rnd() * kinds.length)]} ${Math.round(cx + r * Math.sin(a))} ${Y} ${Math.round(cz + r * Math.cos(a) * 0.6)}`); } };
  const bench = (x, z, f, w) => F(x, Y, z - 1, x, Y, z + 1, `${w}_stairs[facing=${f}]`);
  const posts = (pts, top) => { for (const [x, z] of pts) { F(x, Y, z, x, Y + 1, z, 'oak_fence'); B(x, Y + 2, z, top); } };
  const tmpl = (id, x, z, rot) => c.push(`place template minecraft:${id} ${x} ${Y} ${z} ${rot || 'none'}`);
  const clean = () => c.push(`fill ${x0 - M} ${Y - 2} ${z0 - M} ${x1 + M} ${Y + 6} ${z0 - 4} air replace jigsaw`, `fill ${x0 - M} ${Y + 7} ${z0 - M} ${x1 + M} ${Y + 14} ${z0 - 4} air replace jigsaw`,
    `fill ${x0 - M} ${Y - 2} ${z0 - 3} ${x0 - 4} ${Y + 10} ${z1 + M} air replace jigsaw`, `fill ${x1 + 4} ${Y - 2} ${z0 - 3} ${x1 + M} ${Y + 10} ${z1 + M} air replace jigsaw`);   // template pieces keep their jigsaw blocks
  if (TH.deco === 'cherry') {   // cherry park: blossom trees, a pond with lily pads, stone lanterns, petals everywhere
    for (let k = 0; k < 500; k++) { const x = Math.floor(x0 - M + rnd() * (x1 - x0 + 2 * M)), z = Math.floor(z0 - M + rnd() * (z1 - z0 + 2 * M));
      if (x >= x0 - 1 && x <= x1 + 1 && z >= z0 - 1 && z <= z1 + 1) continue; B(x, Y, z, rnd() < 0.7 ? `pink_petals[flower_amount=${1 + Math.floor(rnd() * 4)}]` : 'short_grass'); }
    F(x0 - 12, Y - 1, cz - 4, x0 - 5, Y - 1, cz + 3, 'water'); F(x0 - 12, Y - 2, cz - 4, x0 - 5, Y - 2, cz + 3, 'mud');
    for (const [x, z] of [[x0 - 10, cz - 2], [x0 - 7, cz + 1], [x0 - 9, cz + 2]]) B(x, Y, z, 'lily_pad');
    for (const [x, z] of [[x0 - 3, z0 - 3], [x1 + 3, z0 - 3], [x0 - 3, z1 + 3], [x1 + 3, z1 + 3]]) { B(x, Y, z, 'stone_bricks'); B(x, Y + 1, z, 'lantern'); }
    for (let k = 0; k < 16; k++) { const a = 2 * Math.PI * k / 16 + rnd() * 0.3, r = 0.5 * (x1 - x0) + 6 + rnd() * 7; c.push(`place feature minecraft:cherry ${Math.round(cx + r * Math.sin(a))} ${Y} ${Math.round(cz + r * Math.cos(a))}`); }
    bench(x1 + 3, cz, 'west', 'cherry');
  } else if (TH.deco === 'village') {   // village square at golden hour: houses around, lamp posts, a well, flowers
    const hs = ['plains_small_house_1', 'plains_small_house_2', 'plains_medium_house_1', 'plains_small_house_3', 'plains_butcher_shop_1', 'plains_small_house_4'];
    tmpl(`village/plains/houses/${hs[0]}`, cx - 14, z0 - 13); tmpl(`village/plains/houses/${hs[2]}`, cx - 4, z0 - 14); tmpl(`village/plains/houses/${hs[4]}`, cx + 6, z0 - 14);
    tmpl(`village/plains/houses/${hs[1]}`, x0 - 13, cz - 4, 'clockwise_90'); tmpl(`village/plains/houses/${hs[3]}`, x1 + 5, cz - 2, 'counterclockwise_90'); clean();
    posts([[x0 - 3, z0 - 3], [x1 + 3, z0 - 3], [x0 - 3, z1 + 3], [x1 + 3, z1 + 3], [cx, z1 + 4]], 'lantern');
    flowers(140); trees(['oak', 'fancy_oak'], 8, 12);
  } else if (TH.deco === 'forest') {   // forest clearing: dark oak, birch and azalea trees, mossy rocks, mushrooms, ferns
    for (let k = 0; k < 420; k++) { const x = Math.floor(x0 - M + rnd() * (x1 - x0 + 2 * M)), z = Math.floor(z0 - M + rnd() * (z1 - z0 + 2 * M));
      if (x >= x0 - 1 && x <= x1 + 1 && z >= z0 - 1 && z <= z1 + 1) continue; B(x, Y, z, ['short_grass', 'fern', 'short_grass', 'brown_mushroom', 'red_mushroom', 'lily_of_the_valley', 'fern'][Math.floor(rnd() * 7)]); }
    for (let k = 0; k < 28; k++) { const a = 2 * Math.PI * k / 28 + rnd() * 0.2, r = 0.5 * (x1 - x0) + 5 + rnd() * 9;
      c.push(`place feature minecraft:${['dark_oak', 'birch', 'azalea_tree', 'oak', 'dark_oak'][k % 5]} ${Math.round(cx + r * Math.sin(a))} ${Y} ${Math.round(cz + r * Math.cos(a))}`); }
    for (const [x, z] of [[x0 - 4, z0 - 3], [x1 + 4, cz], [x0 - 5, z1 + 2]]) c.push(`place feature minecraft:forest_rock ${x} ${Y} ${z}`);
    c.push(`place feature minecraft:huge_red_mushroom ${x1 + 7} ${Y} ${z0 - 4}`);
  } else if (TH.deco === 'park') {   // playground: swings behind, a slide, a sandbox, trees and flowers
    const zs = z0 - 6; for (const x of [cx - 5, cx + 5]) F(x, Y, zs, x, Y + 3, zs, 'oak_fence'); F(cx - 5, Y + 4, zs, cx + 5, Y + 4, zs, 'stripped_oak_log[axis=x]');
    for (const [x, seat] of [[cx - 3, 'yellow_wool'], [cx - 1, 'light_blue_wool'], [cx + 1, 'yellow_wool'], [cx + 3, 'light_blue_wool']]) { F(x, Y + 2, zs, x, Y + 3, zs, 'chain'); B(x, Y + 1, zs, seat); }
    const xs = x1 + 5; F(xs, Y, cz - 1, xs + 1, Y + 2, cz, 'light_blue_concrete'); F(xs, Y + 3, cz - 1, xs + 1, Y + 3, cz, 'yellow_concrete');
    for (let k = 0; k < 4; k++) F(xs + 2 + k, Y + 2 - k, cz - 1, xs + 2 + k, Y + 2 - k, cz, k === 3 ? 'smooth_quartz_slab' : 'smooth_quartz_stairs[facing=west]');
    F(x0 - 9, Y - 1, cz - 3, x0 - 4, Y - 1, cz + 3, 'sand'); F(x0 - 9, Y, cz - 3, x0 - 4, Y, cz - 3, 'oak_slab'); F(x0 - 9, Y, cz + 3, x0 - 4, Y, cz + 3, 'oak_slab'); F(x0 - 9, Y, cz - 3, x0 - 9, Y, cz + 3, 'oak_slab'); F(x0 - 4, Y, cz - 3, x0 - 4, Y, cz + 3, 'oak_slab');
    trees(['oak', 'fancy_oak', 'birch'], 22, 11); flowers(200); bench(x0 - 3, z1 - 2, 'east', 'oak'); bench(x1 + 3, z1 - 2, 'west', 'oak');
  } else if (TH.deco === 'winter') {   // winter village: snowy houses, spruce trees, lanterns, a campfire, snow drifts
    tmpl('village/snowy/houses/snowy_small_house_1', cx - 14, z0 - 12); tmpl('village/snowy/houses/snowy_medium_house_1', cx - 4, z0 - 14); tmpl('village/snowy/houses/snowy_small_house_2', cx + 7, z0 - 12); clean();
    for (let k = 0; k < 300; k++) { const x = Math.floor(x0 - M + rnd() * (x1 - x0 + 2 * M)), z = Math.floor(z0 - M + rnd() * (z1 - z0 + 2 * M));
      if (x >= x0 - 1 && x <= x1 + 1 && z >= z0 - 1 && z <= z1 + 1) continue; B(x, Y, z, `snow[layers=${1 + Math.floor(rnd() * 2)}]`); }
    trees(['spruce', 'pine', 'spruce'], 22, 10); posts([[x0 - 3, z0 - 3], [x1 + 3, z0 - 3], [x0 - 3, z1 + 3], [x1 + 3, z1 + 3]], 'lantern');
    B(x1 + 5, Y, cz, 'campfire'); for (const [x, z, f] of [[x1 + 4, cz, 'east'], [x1 + 6, cz, 'west']]) B(x, Y, z, `spruce_stairs[facing=${f}]`);
  } else if (TH.deco === 'beach') {   // beach boardwalk at sunset: the sea behind, parasols, palm-like trees, sand castles
    F(x0 - M, Y - 1, z0 - M, x1 + M, Y - 1, z0 - 6, 'water'); F(x0 - M, Y - 3, z0 - M, x1 + M, Y - 2, z0 - 6, 'sand');
    for (const [x, z, w] of [[x0 - 5, cz - 4, 'light_blue'], [x1 + 5, cz + 2, 'yellow'], [x0 - 6, z1 + 4, 'white'], [x1 + 6, z1 + 5, 'light_blue']]) {
      F(x, Y, z, x, Y + 2, z, 'birch_fence'); F(x - 1, Y + 3, z - 1, x + 1, Y + 3, z + 1, `${w}_wool`); }
    for (let k = 0; k < 10; k++) { const side = k % 2 ? 1 : -1, x = Math.round(cx + side * (0.5 * (x1 - x0) + 7 + rnd() * 7)), z = Math.round(z0 - 2 + rnd() * (z1 - z0 + 10));
      c.push(`place feature minecraft:jungle_bush ${x} ${Y} ${z}`); }
    for (const [x, z] of [[x0 - 4, z1 + 2], [x1 + 4, z0 - 2]]) { B(x, Y, z, 'sandstone'); B(x, Y + 1, z, 'chiseled_sandstone'); }
  }
  return c;
}

// mineflayer stores the server's movement-speed attribute as 'generic.movement_speed', but its physics reads 'minecraft:movement_speed': without this copy
// the client ignores the Speed effect. The server's own sprinting modifier is left out: the physics adds its own while sprinting.
function speedAttr(b) { const at = b.entity && b.entity.attributes, s = at && at['generic.movement_speed']; if (!s) return;
  at[MSPEED] = {value: s.value, modifiers: (s.modifiers || []).filter((m) => m.uuid !== 'minecraft:sprinting')}; }
function sync() {
  for (const b of bots) speedAttr(b);   // the mirror: real positions into tag_env's arena; full information = each bot always knows where the other is
  for (let j = 0; j < NMAX; j++) { const m = A.bots[j], e = m.entity, p = bots[j].entity.position;
    e.position = new Vec3(p.x - CX, p.y - Y, p.z - CZ); e.velocity = bots[j].entity.velocity.clone(); e.yaw = yaw[j]; e.pitch = 0; e.onGround = bots[j].entity.onGround; }
  for (const m of A.bots) { const v = A.bots[1 - m.slot].entity.position; m.seenAge = 0; m.seenAt = [v.x, v.z]; }
  const [t, r] = A.bots, d = Math.hypot(t.entity.position.x - r.entity.position.x, t.entity.position.z - r.entity.position.z); if (d < A.st.minDist) A.st.minDist = d;
}
function finish(tagged) { if (A.over) return; A.over = true; A.st.tag = tagged ? 1 : 0; A.st.len = A.tick; A.log.push({t: A.tick, ev: tagged ? 'tag' : 'time'}); }

function act(j, a) {
  const m = A.bots[j], b = bots[j], [mv, jump, turn, hit] = a, [fw, st] = MOVES[mv];
  yaw[j] = wrap(yaw[j] + TURNS[turn]); m.entity.yaw = yaw[j]; b.look(yaw[j], 0, true);
  if (j === 0 && hit) { m.sinceAttack = 0; const ve = bots[0].players[name(1)] && bots[0].players[name(1)].entity;
    if (ve && E.aimed(A, m, A.bots[1])) { lastHit = A.tick; b.attack(ve); A.log.push({t: A.tick, ev: 'swing_hit'}); } else b.swingArm(); }
  b.setControlState('forward', fw === 1); b.setControlState('back', fw === -1); b.setControlState('right', st === 1); b.setControlState('left', st === -1);
  b.setControlState('jump', !!jump); b.setControlState('sprint', fw === 1);
}

function pack() { const obs = []; for (let j = 0; j < NMAX; j++) obs.push(...E.features(A, j)); return {obs, gs: E.gstate(A)}; }
function snapshot(first) { return {t: A.tick, H: A.H, over: A.over, log: A.log.splice(0), g: first ? Array.from(A.g) : undefined,
  bots: A.bots.map((m) => { const e = m.entity; return [+e.position.x.toFixed(2), +e.position.z.toFixed(2), +e.yaw.toFixed(2), 1, +e.position.y.toFixed(2)]; })}; }

async function init(m) {
  const cfg = Object.assign({full: 1, wool: 0, script: '', rec: false}, m.cfg || {});
  if (!cfg.full || cfg.wool) throw new Error('tag_real.js supports only full information without blocks');
  if (!rcon) await connect();
  const r = E.init({k: 1, seed: m.seed, cfg}); A = E.arenas[0]; await build();
  return {ok: true, OBS: r.OBS, GDIM: r.GDIM, NMAX, NVEC: r.NVEC, ...pack(), snap: snapshot(true)};
}
async function step(m) {
  for (const j of [0, 1]) if (!A.over) act(j, m.a[j]);
  const late = Date.now() - nextT; lag.push(late); if (late > 0) nextT = Date.now(); await sleep(Math.max(0, nextT - Date.now())); nextT += 100;
  A.tick += 2; for (const b of A.bots) b.sinceAttack += 2;
  sync(); if (!A.over && A.tick >= (CFG.freeze + CFG.T) * 20) finish(false);
  const eps = []; const snap = snapshot(false);
  if (A.over) { await sleep(400);   // a hit lands a moment after the swing: give it time before the game is scored
    lag.sort((a, b) => a - b); eps.push({e: 0, ...A.st, lateSteps: lag.filter((x) => x > 0).length, steps: lag.length, lateP99: lag[Math.floor(lag.length * 0.99)]});
    for (const b of bots) b.clearControlStates(); await sleep(1500); }
  const out = {...pack(), gdone: [A.over ? 1 : 0], eps, snap};
  if (A.over && m.again !== false) { E.reset(A); await build(); Object.assign(out, pack()); out.snap2 = snapshot(true); }
  return out;
}
// ---- puppet: replay a game recorded in the simulator (tag_env.js, rec = true) on the real server, for filming training stages the real driver cannot play
// (blocks, limited sight). Positions come from the recording (teleports every game tick, halfway points in between); blocks and hits are done for real.
// Every frame of such footage is a simulator game shown in Minecraft: say so wherever it is used.
async function puppet(m) {
  const rec = JSON.parse(require('fs').readFileSync(m.rec, 'utf8')), sn = rec.snaps, s0 = sn[0];
  const cfg = Object.assign({full: 1, wool: 0, script: '', rec: false}, m.cfg || {}, {half: s0.H});
  if (!rcon) await connect();
  E.init({k: 1, seed: 1, cfg}); A = E.arenas[0]; A.g = Uint8Array.from(s0.g);
  A.bots.forEach((b, j) => { const [x, z, yw, , y] = s0.bots[j]; b.entity.position = new Vec3(x, y || 0, z); b.entity.yaw = yw; });
  await build(); for (const b of bots) b.physicsEnabled = false;
  const wool = ['red_wool', 'cyan_wool'];   // each bot's wool matches its skin (Chaser red, Evader cyan)
  if (cfg.wool) for (let j = 0; j < NMAX; j++) await R(`item replace entity ${name(j)} weapon.mainhand with ${wool[j]} 64`);
  const tp = (j, p, yw) => R(`tp ${name(j)} ${(CX + p[0]).toFixed(3)} ${(Y + (p[4] || 0)).toFixed(3)} ${(CZ + p[1]).toFixed(3)} ${(180 - yw * 180 / Math.PI).toFixed(1)} 0`);
  const snaps = [], tw = []; let next = Date.now() + 50;
  const wait = async () => { await sleep(Math.max(0, next - Date.now())); next += 50; };
  for (let i = 0; i < sn.length; i++) {
    const a = sn[i], b = sn[i + 1];
    await wait(); await Promise.all(a.bots.map((p, j) => tp(j, p, p[2])));
    snaps.push({...a, g: i === 0 ? s0.g : undefined}); tw.push(Date.now() / 1000);
    for (const e of a.log || []) {
      if (e.ev === 'place') { await R(`setblock ${CX + e.at[0]} ${Y + e.at[2]} ${CZ + e.at[1]} ${wool[e.who]}`); bots[e.who].swingArm(); }
      if (e.ev === 'break') { await R(`setblock ${CX + e.at[0]} ${Y + e.at[2]} ${CZ + e.at[1]} air destroy`); bots[e.who].swingArm(); }
      if (e.ev === 'tag') { const ve = bots[0].players[name(1)] && bots[0].players[name(1)].entity; if (ve) bots[0].attack(ve); else bots[0].swingArm(); }
    }
    if (b) { await wait(); await Promise.all(a.bots.map((p, j) => { const q = b.bots[j], h = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, 0, 0, ((p[4] || 0) + (q[4] || 0)) / 2];
      return tp(j, h, p[2] + wrap(q[2] - p[2]) / 2); })); }
  }
  await sleep(1500); for (const b of bots) b.physicsEnabled = true;
  return {ok: true, ep: rec.ep, cfg, snaps, tw};
}

const rl = readline.createInterface({input: process.stdin});
rl.on('close', async () => { try { for (const b of bots) b.quit(); await rcon.end(); } catch (e) {} process.exit(0); });
let chain = Promise.resolve();
rl.on('line', (l) => { chain = chain.then(async () => { let r; try { const m = JSON.parse(l); r = m.cmd === 'init' ? await init(m) : m.cmd === 'puppet' ? await puppet(m) : await step(m); } catch (err) { r = {error: String(err && err.stack || err)}; } process.stdout.write(JSON.stringify(r) + '\n'); }); });
