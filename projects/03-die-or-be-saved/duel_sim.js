// The copy: stands in for the Minecraft server and the bots' network client when duel_env.js runs with SIM=1 (training).
// The same rules file runs; only "what the server does" is replaced here. The bot's own movement is computed by prismarine-physics,
// the library Mineflayer itself uses, on a world read from the env's grid. Modelled: block changes reaching the bot one tick late,
// lava damage and fire, fall damage (x0.2 onto hay), cactus damage, punch damage with attack cooldown, hurt immunity, knockback,
// death and respawn. No natural regeneration. The numbers were checked against measurements on the real server.
const EventEmitter = require('events');
const mcData = require('minecraft-data')('1.21.4');
const {Physics, PlayerState} = require('prismarine-physics');
const Block = require('prismarine-block')('1.21.4');
const {Vec3} = require('vec3');

const C = {
  blockDelay: 1,      // ticks until a block change exists for the bot's physics
  velDelay: 1,        // ticks until a knockback reaches the punched bot
  kbBase: 0.4, srvVy: -0.0784,   // knockback strength; the server's idea of a standing player's vertical speed (gravity only)
  lavaDmg: 4, fireTicks: 300, fistDmg: 1, cooldown: 5,
};
const CACTUS = new Block(mcData.blocksByName.cactus.id, 0, mcData.blocksByName.cactus.minStateId);   // its collision box is 1/16 smaller on each side
const STONE = new Block(mcData.blocksByName.stone.id, 0, 0), AIR = new Block(mcData.blocksByName.air.id, 0, 0), LAVA = new Block(mcData.blocksByName.lava.id, 0, 0);
const withPos = (b, p) => { const o = Object.create(b); o.position = p; return o; };

module.exports = function makeSim({arenas, cx, Y, HALF, W, HEIGHT}) {
  const bots = [], byName = {}, pending = [];   // pending: [{tick, fn}] delayed effects
  let tick = 0;
  // physics grid per arena (what the bot's client would know): updated from the env grid with a delay
  const pg = (i) => { const A = arenas[i]; if (A._pgOf !== A.g) { A._pg = new Uint8Array(A.g.length); A._pgOf = A.g; } return A._pg; };
  const world = (i) => ({getBlock: (p) => {
    const ix = Math.floor(p.x) - (cx(i) - HALF), iy = Math.floor(p.y) - Y, iz = Math.floor(p.z) + HALF;
    if (ix < 0 || ix >= W || iz < 0 || iz >= W || iy < 0) return withPos(STONE, p);
    if (iy >= HEIGHT) return withPos(iy === HEIGHT + 4 ? STONE : AIR, p);   // lid
    const k = (iy * W + iz) * W + ix, v = pg(i)[k]; if (v === 1 && arenas[i].kind && arenas[i].kind.get(k) === 'cactus') return withPos(CACTUS, p);
    return withPos(v === 1 ? STONE : v === 2 ? LAVA : AIR, p); }});
  const worlds = [], physics = Physics(mcData, {getBlock: () => AIR});
  const later = (d, fn) => { if (d <= 0) fn(); else pending.push({tick: tick + d, fn}); };

  function setCell(i, k, v) { const g = arenas[i].g; later(C.blockDelay, () => { if (arenas[i].g === g) pg(i)[k] = v; }); }

  function makeBot(name, i) {
    const b = new EventEmitter(); b.setMaxListeners(0);
    Object.assign(b, {username: name, arena: i, version: '1.21.4', health: 20, food: 20, _died: false, jumpTicks: 0, jumpQueued: false, fireworkRocketDuration: 0,
      inventory: {slots: []}, game: {gameMode: 'survival'}, control: {forward: false, back: false, left: false, right: false, jump: false, sprint: false, sneak: false},
      invul: 0, lastHurt: 0, fire: 0, fall: 0, sinceAttack: 100, alive: true, spawn: null, players: byName});
    b.entity = {position: new Vec3(cx(i) + 0.5, Y, 0.5), velocity: new Vec3(0, 0, 0), onGround: true, isInWater: false, isInLava: false, isInWeb: false,
      isCollidedHorizontally: false, isCollidedVertically: true, yaw: 0, pitch: 0, effects: {}, attributes: {}, elytraFlying: false, bot: b};
    b.setControlState = (k, v) => { b.control[k] = !!v; };
    b.look = (yaw, pitch) => { b.entity.yaw = yaw; b.entity.pitch = pitch; };
    b.setQuickBarSlot = (s) => { b.quickBarSlot = s; };
    b.swingArm = () => {};
    b.quit = () => {};
    b.respawn = () => { b.health = 20; b.alive = true; b.fire = 0; b.fall = 0; b.invul = 0; b.lastHurt = 0;
      if (b.spawn) b.entity.position = new Vec3(...b.spawn); b.entity.velocity = new Vec3(0, 0, 0); b.emit('spawn'); };
    b.attack = (ent) => attack(b, ent.bot);
    bots.push(b); byName[name] = b; while (worlds.length <= i) worlds.push(world(worlds.length));
    return b;
  }

  // the server's own test for "in lava" (wider than the movement code's): the player's box, shrunk by 0.001, touches lava fluid.
  // A lava source is 8/9 of a block high unless lava is above it.
  function touchesLava(b) {
    const p = b.entity.position, i = b.arena, g = pg(i), x0 = p.x - 0.299, x1 = p.x + 0.299, z0 = p.z - 0.299, z1 = p.z + 0.299, y0 = p.y + 0.001, y1 = p.y + 1.799;
    for (let wy = Math.floor(y0); wy <= Math.floor(y1); wy++) { const iy = wy - Y; if (iy < 0 || iy >= HEIGHT) continue;
      for (let wx = Math.floor(x0); wx <= Math.floor(x1); wx++) { const ix = wx - (cx(i) - HALF); if (ix < 0 || ix >= W) continue;
        for (let wz = Math.floor(z0); wz <= Math.floor(z1); wz++) { const iz = wz + HALF; if (iz < 0 || iz >= W) continue;
          if (g[(iy * W + iz) * W + ix] !== 2) continue;
          const full = iy + 1 < HEIGHT && g[((iy + 1) * W + iz) * W + ix] === 2;
          if (y0 < wy + (full ? 1 : 8 / 9)) return true; } } }
    return false;
  }
  function onHay(b) {   // the block under the middle of the feet is a hay bale (the env keeps arenas[i].hay: a set of grid cells)
    const A = arenas[b.arena]; if (!A.hay || !A.hay.size) return false; const p = b.entity.position;
    const ix = Math.floor(p.x) - (cx(b.arena) - HALF), iy = Math.floor(p.y - 0.01) - Y, iz = Math.floor(p.z) + HALF;
    return A.hay.has((iy * W + iz) * W + ix);
  }
  function hurt(b, d) {   // vanilla hurt immunity: within 10 ticks of a hit only the excess over the last damage counts
    if (!b.alive || d <= 0) return false;
    if (b.invul > 10) { if (d <= b.lastHurt) return false; b.health -= d - b.lastHurt; b.lastHurt = d; }
    else { b.health -= d; b.lastHurt = d; b.invul = 20; }
    if (b.health <= 0) die(b);
    return true;
  }
  function die(b) { if (!b.alive) return; b.health = 0; b.alive = false; b._died = true; b.emit('death'); }

  function attack(a, v) {   // a punch with the empty hand
    if (!a.alive || !v || !v.alive) return;
    const s = Math.min(1, (a.sinceAttack + 0.5) / C.cooldown), dmg = C.fistDmg * (0.2 + s * s * 0.8); a.sinceAttack = 0;
    const invulBefore = v.invul > 10;
    if (!hurt(v, dmg)) return;
    if (invulBefore) return;   // extra damage inside the immunity window gives no new knockback
    const dx = a.entity.position.x - v.entity.position.x, dz = a.entity.position.z - v.entity.position.z, d = Math.hypot(dx, dz) || 1;
    // the server computes the knockback from its own (near zero) idea of the player's speed and sends the result; upwards only when on the ground
    const vx = -dx / d * C.kbBase, vz = -dz / d * C.kbBase, vy = v.entity.onGround ? Math.min(0.4, C.srvVy / 2 + C.kbBase) : C.srvVy;
    later(C.velDelay, () => { if (v.alive) v.entity.velocity = new Vec3(vx, vy, vz); });
  }

  function simTick() {
    tick++;
    { const due = [], keep = []; for (const q of pending) (q.tick <= tick ? due : keep).push(q); pending.length = 0; pending.push(...keep); for (const q of due) q.fn(); }   // due effects, in the order they were queued
    for (const b of bots) {
      if (!b.alive) continue;
      const e = b.entity, y0 = e.position.y;
      const st = new PlayerState(b, b.control); physics.simulatePlayer(st, worlds[b.arena]); st.apply(b);
      b.sinceAttack++; if (b.invul > 0) b.invul--;
      // fall damage: distance fallen minus 3, rounded up; x0.2 onto hay
      const dy = e.position.y - y0;
      if (e.isInLava) b.fall *= 0.5; else if (dy < 0 && !e.onGround) b.fall -= dy;
      if (e.onGround) { if (b.fall > 3) hurt(b, Math.ceil((b.fall - 3) * (onHay(b) ? 0.2 : 1))); b.fall = 0; }
      if (!b.alive) continue;
      // lava and fire
      if (touchesLava(b)) { b.fire = C.fireTicks; hurt(b, C.lavaDmg); }
      else if (b.fire > 0) { b.fire--; if (b.fire % 20 === 0) hurt(b, 1); }
      if (!b.alive) continue;
      // cactus (the player's box, shrunk by 1e-5, overlaps a cactus cell): 1 damage per tick, which hurt immunity makes 1 per 10 ticks
      const A = arenas[b.arena];
      if (A.kind && A.kind.size) { const p = e.position, ox = cx(b.arena) - HALF, kindAt = (x, y, z) => { const ix = Math.floor(x) - ox, iy = Math.floor(y) - Y, iz = Math.floor(z) + HALF;
          return (ix < 0 || ix >= W || iz < 0 || iz >= W || iy < 0 || iy >= HEIGHT) ? undefined : A.kind.get((iy * W + iz) * W + ix); };
        let cac = false; for (const x of [p.x - 0.3 + 1e-5, p.x + 0.3 - 1e-5]) for (const z of [p.z - 0.3 + 1e-5, p.z + 0.3 - 1e-5]) for (const y of [p.y + 1e-5, p.y + 0.9, p.y + 1.8 - 1e-5]) if (kindAt(x, y, z) === 'cactus') cac = true;
        if (cac) hurt(b, 1); }
    }
  }

  // the few server commands the rules file sends that matter without a server
  function command(cmd) {
    let m;
    if ((m = cmd.match(/^tp (\S+) (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)(?: (-?[\d.]+) (-?[\d.]+))?/))) { const b = byName[m[1]]; if (!b) return '';
      b.entity.position = new Vec3(+m[2], +m[3], +m[4]); b.entity.velocity = new Vec3(0, 0, 0); b.fall = 0;
      if (m[5] !== undefined) b.entity.yaw = Math.PI - (+m[5]) * Math.PI / 180;   // Minecraft yaw (deg, 0 = +z) -> Mineflayer yaw (rad, 0 = -z)
    } else if ((m = cmd.match(/^kill (\w+)$/))) { const b = byName[m[1]]; if (b) die(b);
    } else if ((m = cmd.match(/^effect give (\S+) minecraft:instant_health/))) { const b = byName[m[1]]; if (b && b.alive) b.health = 20;
    } else if ((m = cmd.match(/^spawnpoint (\S+) (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)/))) { const b = byName[m[1]]; if (b) b.spawn = [+m[2] + 0.5, +m[3], +m[4] + 0.5]; }
    return '';
  }
  return {makeBot, simTick, command, setCell};
};
