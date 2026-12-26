"""Parkour physics: a line-by-line Python copy of the part of prismarine-physics (Mineflayer's player physics, v1.11.1)
that a player on full solid blocks uses: walking, sprinting, jumping, air control, gravity, drag, box collisions and
step-up. Not copied (never used on a block course): water, lava, ladders, webs, sneaking, soul sand, honey, slime,
elytra, potions. Checked tick by tick against the original with mc/pk_ref.js (lab/pk_phys_check.py).
"""
import math
import struct


def fround(x):
    return struct.unpack("f", struct.pack("f", x))[0]


GRAVITY = 0.08
AIRDRAG = fround(1 - 0.02)
NEGLIGIBLE = 0.003
STEP = 0.6
HALF_W = 0.3
HEIGHT = 1.8
AIR_INERTIA = 0.91
AIR_ACCEL = 0.02
SLIP = 0.6
JUMP_V = fround(0.42)
JUMP_COOLDOWN = 10
WALK = 0.1
SPRINT_MOD = 0.3


class Box:
    __slots__ = ("x0", "y0", "z0", "x1", "y1", "z1")

    def __init__(self, x0, y0, z0, x1, y1, z1):
        self.x0, self.y0, self.z0, self.x1, self.y1, self.z1 = x0, y0, z0, x1, y1, z1

    def copy(self):
        return Box(self.x0, self.y0, self.z0, self.x1, self.y1, self.z1)

    def extend(self, dx, dy, dz):
        if dx < 0: self.x0 += dx
        else: self.x1 += dx
        if dy < 0: self.y0 += dy
        else: self.y1 += dy
        if dz < 0: self.z0 += dz
        else: self.z1 += dz
        return self

    def offset(self, dx, dy, dz):
        self.x0 += dx; self.x1 += dx; self.y0 += dy; self.y1 += dy; self.z0 += dz; self.z1 += dz
        return self

    # self = block box, o = player box (same as AABB.computeOffset* in prismarine-physics)
    def off_x(self, o, d):
        if o.y1 > self.y0 and o.y0 < self.y1 and o.z1 > self.z0 and o.z0 < self.z1:
            if d > 0.0 and o.x1 <= self.x0: d = min(self.x0 - o.x1, d)
            elif d < 0.0 and o.x0 >= self.x1: d = max(self.x1 - o.x0, d)
        return d

    def off_y(self, o, d):
        if o.x1 > self.x0 and o.x0 < self.x1 and o.z1 > self.z0 and o.z0 < self.z1:
            if d > 0.0 and o.y1 <= self.y0: d = min(self.y0 - o.y1, d)
            elif d < 0.0 and o.y0 >= self.y1: d = max(self.y1 - o.y0, d)
        return d

    def off_z(self, o, d):
        if o.x1 > self.x0 and o.x0 < self.x1 and o.y1 > self.y0 and o.y0 < self.y1:
            if d > 0.0 and o.z1 <= self.z0: d = min(self.z0 - o.z1, d)
            elif d < 0.0 and o.z0 >= self.z1: d = max(self.z1 - o.z0, d)
        return d


class Player:
    def __init__(self, x, y, z, yaw=0.0):
        self.x, self.y, self.z = x, y, z
        self.vx = self.vy = self.vz = 0.0
        self.yaw = yaw
        self.on_ground = False
        self.hcol = False
        self.jump_ticks = 0


def player_box(x, y, z):
    return Box(x - HALF_W, y, z - HALF_W, x + HALF_W, y + HEIGHT, z + HALF_W)


def nearby(solid, q):
    out = []
    for y in range(math.floor(q.y0) - 1, math.floor(q.y1) + 1):
        for z in range(math.floor(q.z0), math.floor(q.z1) + 1):
            for x in range(math.floor(q.x0), math.floor(q.x1) + 1):
                if (x, y, z) in solid:
                    out.append(Box(x, y, z, x + 1, y + 1, z + 1))
    return out


def move(p, solid, dx, dy, dz):
    ovx, ovy, ovz = dx, dy, dz
    bb = player_box(p.x, p.y, p.z)
    bbs = nearby(solid, bb.copy().extend(dx, dy, dz))
    old = bb.copy()
    for b in bbs: dy = b.off_y(bb, dy)
    bb.offset(0, dy, 0)
    for b in bbs: dx = b.off_x(bb, dx)
    bb.offset(dx, 0, 0)
    for b in bbs: dz = b.off_z(bb, dz)
    bb.offset(0, 0, dz)

    if STEP > 0 and (p.on_ground or (dy != ovy and ovy < 0)) and (dx != ovx or dz != ovz):
        cx, cy, cz, cbb = dx, dy, dz, bb.copy()
        dy = STEP
        bbs2 = nearby(solid, old.copy().extend(ovx, dy, ovz))
        b1, b2 = old.copy(), old.copy()
        bxz = b1.copy().extend(dx, 0, dz)
        dy1 = dy2 = dy
        for b in bbs2:
            dy1 = b.off_y(bxz, dy1)
            dy2 = b.off_y(b2, dy2)
        b1.offset(0, dy1, 0); b2.offset(0, dy2, 0)
        dx1 = dx2 = ovx
        for b in bbs2:
            dx1 = b.off_x(b1, dx1)
            dx2 = b.off_x(b2, dx2)
        b1.offset(dx1, 0, 0); b2.offset(dx2, 0, 0)
        dz1 = dz2 = ovz
        for b in bbs2:
            dz1 = b.off_z(b1, dz1)
            dz2 = b.off_z(b2, dz2)
        b1.offset(0, 0, dz1); b2.offset(0, 0, dz2)
        if dx1 * dx1 + dz1 * dz1 > dx2 * dx2 + dz2 * dz2:
            dx, dy, dz, bb = dx1, -dy1, dz1, b1
        else:
            dx, dy, dz, bb = dx2, -dy2, dz2, b2
        for b in bbs2: dy = b.off_y(bb, dy)
        bb.offset(0, dy, 0)
        if cx * cx + cz * cz >= dx * dx + dz * dz:
            dx, dy, dz, bb = cx, cy, cz, cbb

    p.x, p.y, p.z = bb.x0 + HALF_W, bb.y0, bb.z0 + HALF_W
    p.hcol = dx != ovx or dz != ovz
    vcol = dy != ovy
    p.on_ground = vcol and ovy < 0
    if dx != ovx: p.vx = 0.0
    if dz != ovz: p.vz = 0.0
    if dy != ovy: p.vy = 0.0


def heading(p, strafe, forward, mult):
    speed = math.sqrt(strafe * strafe + forward * forward)
    if speed < 0.01:
        return
    speed = mult / max(speed, 1)
    strafe *= speed
    forward *= speed
    yaw = math.pi - p.yaw
    s, c = math.sin(yaw), math.cos(yaw)
    p.vx -= strafe * c + forward * s
    p.vz += forward * c - strafe * s


def tick(p, solid, forward=0, back=0, left=0, right=0, jump=0, sprint=0):
    """One game tick (1/20 s). Same order of operations as prismarine-physics simulatePlayer."""
    if abs(p.vx) < NEGLIGIBLE: p.vx = 0.0
    if abs(p.vy) < NEGLIGIBLE: p.vy = 0.0
    if abs(p.vz) < NEGLIGIBLE: p.vz = 0.0
    if jump:
        if p.jump_ticks > 0: p.jump_ticks -= 1
        if p.on_ground and p.jump_ticks == 0:
            p.vy = JUMP_V
            if sprint:
                yaw = math.pi - p.yaw
                p.vx -= math.sin(yaw) * 0.2
                p.vz += math.cos(yaw) * 0.2
            p.jump_ticks = JUMP_COOLDOWN
    else:
        p.jump_ticks = 0
    strafe = (right - left) * 0.98
    fwd = (forward - back) * 0.98
    # On the ground, friction always uses ground inertia. Air also has slipperiness 0.6 (as in vanilla, and in Mineflayer
    # because a real world returns an air block, not null). This fixes an earlier edge-jump bonus.
    if p.on_ground:
        speed = WALK + WALK * SPRINT_MOD if sprint else WALK  # attribute operation 2, same rounding as JS
        inertia = SLIP * 0.91
        accel = max(speed * (0.1627714 / (inertia * inertia * inertia)), 0.0)
    else:
        accel = AIR_ACCEL + (AIR_ACCEL * 0.3 if sprint else 0.0)
        inertia = AIR_INERTIA
    heading(p, strafe, fwd, accel)
    move(p, solid, p.vx, p.vy, p.vz)
    p.vy -= GRAVITY
    p.vy *= AIRDRAG
    p.vx *= inertia
    p.vz *= inertia
