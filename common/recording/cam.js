// Cinematic camera for filming bots in the real Minecraft client. The filming client (a spectator) spectates an invisible armor stand
// tagged "cam" that this script moves 20 times a second over RCON. The client interpolates entity moves, so the view is smooth
// (teleporting the player itself is not). Camera height is fixed to the arena floor so jumps do not shake the view.
// Usage: node cam.js <schedule.json | mode> [real seconds]
//   env: RCON_PORT, RCON_PASSWORD, CAM_VIEWER (filming account), CAM_TARGET (bot to film), CAM_ARENA_X/Y (arena centre),
//        CAM_SPEED (game speed while filming, e.g. 0.3333; schedule times are game seconds), CAM_LOG (file for yaw/pitch log)
// Modes: tripod (fixed spot, slow pan with a dead zone), anchor (tripod placed near the target at each cut, re-placed when the target
//   gets too far or too close), wide, follow, orbit, low, top, fp (first person). Shots change by hard cuts.
// schedule.json: [{"t": 0, "mode": "tripod", "x": -16, "y": 11, "z": 0}, {"t": 5, "mode": "anchor", "dx": -7, "dy": 3.5, "dz": 4}, ...]
const {Rcon} = require('rcon-client');
const fs = require('fs');
const PORT = Number(process.env.RCON_PORT || 25576), VIEWER = process.env.CAM_VIEWER || 'Filmer', TARGET = process.env.CAM_TARGET || 'Unit01';
const AX = Number(process.env.CAM_ARENA_X || 3000), AY = Number(process.env.CAM_ARENA_Y || -60), AZ = 0;
const arg = process.argv[2] || 'follow', DUR = Number(process.argv[3] || 600), SPEED = Number(process.env.CAM_SPEED || 1);   // DUR in real seconds
const schedule = arg.endsWith('.json') ? JSON.parse(fs.readFileSync(arg, 'utf8')) : [{t: 0, mode: arg}];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const lerp = (a, b, k) => a + (b - a) * k;
const angLerp = (a, b, k) => { let d = b - a; while (d > 180) d -= 360; while (d < -180) d += 360; return a + d * k; };
// Minecraft yaw: 0 = +z (south), 90 = -x (west); pitch: + = looking down
const look = (from, to) => { const dx = to[0] - from[0], dy = to[1] - from[1], dz = to[2] - from[2];
  return [Math.atan2(-dx, dz) * 180 / Math.PI, -Math.atan2(dy, Math.hypot(dx, dz)) * 180 / Math.PI]; };

(async () => {
  const r = await Rcon.connect({host: '127.0.0.1', port: PORT, password: process.env.RCON_PASSWORD || 'botcamp'});
  await r.send('kill @e[tag=cam]');
  await r.send(`summon armor_stand ${AX} ${AY + 8} ${AZ + 14} {Invisible:1b,NoGravity:1b,Marker:1b,Invulnerable:1b,Tags:["cam"]}`);
  await r.send(`gamemode spectator ${VIEWER}`);
  await r.send(`effect give ${VIEWER} minecraft:night_vision infinite 0 true`);
  // hide name tags: the bot joins a team whose name tags are never shown (re-sent below until the bot exists)
  await r.send('team add notag'); await r.send('team modify notag nametagVisibility never');
  let anchorPos = null, aimS = null, lastS = null, lastTeam = 0, lastSpecT = 0, tgt = [AX, AY, AZ], cam = [AX, AY + 8, AZ + 14], rot = [180, 30], fp = false, lastSpectate = '';
  const t0 = Date.now();
  while ((Date.now() - t0) / 1000 < DUR) {
    const tick = Date.now(), t = (tick - t0) / 1000 * SPEED;   // schedule times are game seconds
    const S = schedule.filter((s) => s.t <= t).pop() || schedule[0];
    const dtGame = 0.05 * SPEED;
    let p = null;
    try { const m = (await r.send(`data get entity ${TARGET} Pos`)).match(/\[(-?[\d.]+)d, (-?[\d.]+)d, (-?[\d.]+)d\]/); if (m) p = m.slice(1, 4).map(Number); } catch (e) {}
    if (p && tick - lastTeam > 2000) { await r.send(`team join notag ${TARGET}`); lastTeam = tick; }
    if (p) tgt = tgt.map((v, i) => lerp(v, p[i], S.mode === 'fp' ? 1 : 1 - Math.exp(-dtGame / 0.3)));
    const T = [tgt[0], AY + 1.2, tgt[2]];   // height fixed to the arena floor: following jumps made the view bob (motion sickness)
    let want, aim;
    if (S.mode === 'anchor') {   // tripod placed near the target at each cut (offset dx,dy,dz; keep dx < 0 so the sunset is behind the camera)
      const dA = anchorPos ? Math.hypot(T[0] - anchorPos[0], T[2] - anchorPos[2]) : 0, far = anchorPos && (dA > (S.maxDist ?? 13) || dA < (S.minDist ?? 3.5));
      if (!anchorPos || S !== lastS || far) {
        anchorPos = [Math.max(AX - 11.5, Math.min(AX + 11.5, T[0] + (S.dx ?? -7))), AY + (S.dy ?? 4), Math.max(AZ - 11.5, Math.min(AZ + 11.5, T[2] + (S.dz ?? 4)))];
        aimS = [T[0], T[1], T[2]]; if (far) lastS = null;   // re-anchor = hard cut
      }
      want = anchorPos;
      const dx = T[0] - aimS[0], dz = T[2] - aimS[2], d = Math.hypot(dx, dz), dead = S.dead ?? Math.max(0.6, 0.15 * dA);
      if (d > dead) { const k = 1 - Math.exp(-dtGame / (S.tau ?? 0.7)), m = (d - dead) / d; aimS = [aimS[0] + dx * m * k, T[1], aimS[2] + dz * m * k]; }
      aim = aimS;
    } else if (S.mode === 'tripod') {   // fixed position (arena-relative), slow pan with a dead zone; the calm default
      want = [AX + (S.x ?? 10), AY + (S.y ?? 6), AZ + (S.z ?? 10)];
      if (!aimS || S !== lastS) aimS = [T[0], T[1], T[2]];
      const dx = T[0] - aimS[0], dz = T[2] - aimS[2], d = Math.hypot(dx, dz), dead = S.dead ?? 2.0;
      if (d > dead) { const k = 1 - Math.exp(-dtGame / (S.tau ?? 0.9)), m = (d - dead) / d; aimS = [aimS[0] + dx * m * k, T[1], aimS[2] + dz * m * k]; }
      aim = aimS;
    } else if (S.mode === 'wide') { const a = (S.yaw0 ?? 0.2) + t * (S.spin ?? 0.03); want = [AX + Math.sin(a) * (S.dist ?? 20), AY + (S.h ?? 16), AZ + Math.cos(a) * (S.dist ?? 20)]; aim = [lerp(AX, T[0], 0.4), AY, lerp(AZ, T[2], 0.4)]; }
    else if (S.mode === 'top') { want = [AX, AY + (S.h ?? 34), AZ + 0.01]; aim = [AX, AY, AZ]; }
    else if (S.mode === 'orbit') { const a = (S.yaw0 ?? 0) + t * (S.spin ?? 0.35); want = [T[0] + Math.sin(a) * (S.dist ?? 6), T[1] + (S.h ?? 2.5), T[2] + Math.cos(a) * (S.dist ?? 6)]; aim = T; }
    else if (S.mode === 'low') { const a = S.yaw0 ?? 0.6; want = [T[0] + Math.sin(a) * (S.dist ?? 4), AY + 0.6, T[2] + Math.cos(a) * (S.dist ?? 4)]; aim = [T[0], T[1] + 0.3, T[2]]; }
    else { // follow: stay on the arena-centre side of the target so the wall never blocks the view
      const dx = AX - T[0], dz = AZ - T[2], n = Math.hypot(dx, dz) || 1, w = Math.min(1, n / 7), a = S.yaw0 ?? 0.5;
      let ux = Math.sin(a) * (1 - w) + (dx / n) * w, uz = Math.cos(a) * (1 - w) + (dz / n) * w; const un = Math.hypot(ux, uz) || 1; ux /= un; uz /= un;
      want = [T[0] + ux * (S.dist ?? 7), T[1] + (S.h ?? 4), T[2] + uz * (S.dist ?? 7)]; aim = T; }
    if (S.mode === 'fp') {
      if (lastSpectate !== 'fp' || tick - lastSpecT > 1000) { await r.send(`spectate ${TARGET} ${VIEWER}`); lastSpectate = 'fp'; lastSpecT = tick; }
    } else {
      const cut = S !== lastS; lastS = S;
      const kp = cut ? 1 : 1 - Math.exp(-dtGame / 0.8), kr = cut ? 1 : 1 - Math.exp(-dtGame / (S.mode === 'tripod' ? 0.25 : 0.6));
      cam = cam.map((v, i) => lerp(v, want[i], kp));
      const [yaw, pitch] = look(cam, aim);
      rot = [angLerp(rot[0], yaw, kr), lerp(rot[1], pitch, kr)];
      if (process.env.CAM_LOG) fs.appendFileSync(process.env.CAM_LOG, `${t.toFixed(3)} ${rot[0].toFixed(2)} ${rot[1].toFixed(2)}\n`);
      await r.send(`tp @e[tag=cam,limit=1] ${cam[0].toFixed(3)} ${cam[1].toFixed(3)} ${cam[2].toFixed(3)} ${rot[0].toFixed(2)} ${rot[1].toFixed(2)}`);
      if (lastSpectate !== 'cam' || tick - lastSpecT > 1000) { await r.send(`spectate @e[tag=cam,limit=1] ${VIEWER}`); lastSpectate = 'cam'; lastSpecT = tick; }   // re-sent every second: the client ignores it while loading
    }
    await sleep(Math.max(0, 50 - (Date.now() - tick)));
  }
  r.end();
})().catch((e) => { console.error(e.message); process.exit(1); });
