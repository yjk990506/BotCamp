// Parkour physics reference: run Mineflayer's own physics (prismarine-physics) on a block course with a fixed control sequence.
// The Python copy (lab/pk_phys.py) is checked against this tick by tick.
// Usage: node pk_ref.js <case.json>   case = {blocks: [[x,y,z],...], start: [x,y,z], yaw, controls: [{forward,back,left,right,jump,sprint,yaw}, ...]}
// Prints one JSON line per tick: [x, y, z, vx, vy, vz, onGround]
const fs = require('fs')
const { Physics } = require('prismarine-physics')
const { Vec3 } = require('vec3')
const mcData = require('minecraft-data')('1.21.4')

const c = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'))
const stone = mcData.blocksByName.stone.id
const air = mcData.blocksByName.air.id
const solid = new Set(c.blocks.map(b => b.join(',')))
const world = {
  getBlock (p) {
    const x = Math.floor(p.x); const y = Math.floor(p.y); const z = Math.floor(p.z)
    // a real Minecraft world returns an air block (no shapes), never null; null would make prismarine skip ground friction
    if (!solid.has(`${x},${y},${z}`)) return { type: air, position: new Vec3(x, y, z), shapes: [], boundingBox: 'empty', metadata: 0, name: 'air' }
    return { type: stone, position: new Vec3(x, y, z), shapes: [[0, 0, 0, 1, 1, 1]], metadata: 0, name: 'stone' }
  }
}
const physics = Physics(mcData, world)
const e = {
  pos: new Vec3(...c.start), vel: new Vec3(0, 0, 0), onGround: false, isInWater: false, isInLava: false, isInWeb: false,
  isCollidedHorizontally: false, isCollidedVertically: false, elytraFlying: false, elytraEquipped: false, fireworkRocketDuration: 0,
  yaw: c.yaw || 0, pitch: 0, jumpTicks: 0, jumpQueued: false, jumpBoost: 0, speed: 0, slowFalling: 0, levitation: 0, dolphinsGrace: 0,
  depthStrider: 0, attributes: {}, control: { forward: false, back: false, left: false, right: false, jump: false, sprint: false, sneak: false }
}
const out = []
for (const k of c.controls) {
  for (const n of ['forward', 'back', 'left', 'right', 'jump', 'sprint']) e.control[n] = !!k[n]
  if (k.yaw !== undefined) e.yaw = k.yaw
  physics.simulatePlayer(e, world)
  out.push(JSON.stringify([e.pos.x, e.pos.y, e.pos.z, e.vel.x, e.vel.y, e.vel.z, e.onGround ? 1 : 0]))
}
process.stdout.write(out.join('\n') + '\n')
