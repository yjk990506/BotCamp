"""Parkour v2 (v3 rules: runner can strafe, walls only on gaps of 2+ air blocks): courses with obstacles (still only full blocks, so the physics copy stays exact).

Platform i is placed relative to platform i-1 by the designer: forward dz 1..5, side dx -2..2, height dy -1..1, and a
feature: 0 none, 1 wall (a floating 3-block column in the middle of the gap, blocking the straight line), 2 ceiling over
the new platform (a block 3 above it: no room to jump on or off it = head-hitter), 3 ceiling over the previous platform
(head-hitter take-off). A feature that would overlap a platform or the 2 cells of headroom above any platform is dropped.
300 choices. The runner sees, besides the v1 features, the solid blocks around it (5 x 6 x 7 cells).
Everything else (actions, rewards, ends, start pad) is as in v1 (pk_env.py).
"""
import math, os
WALL_OFF = int(os.environ.get("PK_WALL_OFF", "0"))   # 1 = wall stands one block to the side of the straight line (blocks the lazy line, leaves a way round)
SHAPE = float(os.environ.get("PK_SHAPE", "0"))   # potential-based shaping weight: reward for getting closer to the next platform (0 = off)
import numpy as np
import pk_phys as P
from pk_env import LOOK, MOVES, TICK_PEN
STRAFE = ("none", "left", "right")
ACTIONS = [(m, j, l, st) for m in range(4) for j in (0, 1) for l in range(3) for st in range(3)]   # 72: v1 actions x strafe (A/D keys)

DZ = (1, 2, 3, 4, 5)
DX = (-2, -1, 0, 1, 2)
DY = (-1, 0, 1)
NO_WALL = int(os.environ.get("PK_NO_WALL", "0"))   # 1 = v6: no wall columns, only real parkour elements (gaps, heights, head-hitters, low ceilings)
FEAT = (0, 2, 3) if NO_WALL else (0, 1, 2, 3)
CHOICES = [(dz, dx, dy, f) for dz in DZ for dx in DX for dy in DY for f in FEAT]   # 300
GX, GY, GZ = (-2, 2), (-2, 3), (-5, 1)            # local grid around the runner's cell (x, y, z ranges, inclusive)
NGRID = (GX[1] - GX[0] + 1) * (GY[1] - GY[0] + 1) * (GZ[1] - GZ[0] + 1)   # 210
OBS_RUNNER = 20 + NGRID
DES_SLOT = 7


def build(choices, with_feats=False):
    """choices: indices into CHOICES -> platform centres [(cx, top, cz)], solid block set (platforms + obstacles)
    (+ list of (kind, cells) of the obstacles actually placed if with_feats)."""
    solid = {(x, 64, z) for x in (-1, 0, 1) for z in (-1, 0, 1)}
    cells = [(0, 64, 0)]                      # platform cells (pad centre stands for the pad)
    x, y, z = 0, 64, -1
    plats = [(0.5, 65.0, 0.5)]
    for c in choices:
        dz, dx, dy, _ = CHOICES[c]
        px, py, pz = x, y, z
        x, y, z = x + dx, y + dy, z - dz
        solid.add((x, y, z)); cells.append((x, y, z))
        plats.append((x + 0.5, y + 1.0, z + 0.5))
    # obstacles after all platforms are known, so none can cover a platform or its headroom
    keep_free = set(solid)
    for (cx, cy, cz) in cells:
        keep_free |= {(cx, cy + 1, cz), (cx, cy + 2, cz)}
    for xx in (-1, 0, 1):
        for zz in (-1, 0, 1): keep_free |= {(xx, 65, zz), (xx, 66, zz)}
    feats, prev = [], (0, 64, -1)
    for i, c in enumerate(choices):
        dz, dx, dy, f = CHOICES[c]
        cur = cells[i + 1]
        if f == 1 and dz >= 3:     # a wall needs at least 2 air blocks of gap, otherwise there is no way around it
            mx, mz = round((prev[0] + cur[0]) / 2), round((prev[2] + cur[2]) / 2)
            if WALL_OFF: mx += 1 if (i % 2 == 0) else -1
            base = max(prev[1], cur[1]) + 1
            new = [(mx, base + k, mz) for k in range(3)]
        elif f == 2:
            new = [(cur[0], cur[1] + 3, cur[2])]
        elif f == 3:
            new = [(prev[0], prev[1] + 3, prev[2])]
        else:
            new = []
        if new and not any(b in keep_free or b in solid for b in new):
            solid |= set(new); feats.append((f, new))
        prev = cur
    return (plats, solid, feats) if with_feats else (plats, solid)


class Runs:
    """B runners, one per course, stepped together (as pk_env.Runs, plus the local block grid)."""

    def __init__(self, courses, T=None):
        self.B = len(courses)
        self.N = len(courses[0])
        self.T = T or 40 + 30 * self.N
        self.plats, self.solid = zip(*[build(c) for c in courses])
        self.low = np.array([min(p[1] for p in pl) for pl in self.plats])
        self.p = [P.Player(0.5, 65.0, 0.5, 0.0) for _ in range(self.B)]
        for p in self.p: p.on_ground = True
        self.best = np.zeros(self.B, int)
        self.done = np.zeros(self.B, bool)
        self.t = 0
        self.ret = np.zeros(self.B)
        self.fell = np.zeros(self.B, bool)
        # dense occupancy per course for the grid observation
        self.occ, self.off = [], []
        for s in self.solid:
            a = np.array(sorted(s)); lo = a.min(0) - 8; hi = a.max(0) + 8
            g = np.zeros(hi - lo + 1, np.float32); g[tuple((a - lo).T)] = 1
            self.occ.append(g); self.off.append(lo)

    def _on(self, b):
        p = self.p[b]
        if not p.on_ground: return -1
        for i in range(len(self.plats[b]) - 1, -1, -1):
            cx, top, cz = self.plats[b][i]
            w = 1.8 if i == 0 else 0.8
            if abs(p.y - top) < 1e-6 and abs(p.x - cx) < w and abs(p.z - cz) < w:
                return i
        return -1

    def grid(self, b):
        p, g, lo = self.p[b], self.occ[b], self.off[b]
        c = np.array([math.floor(p.x), math.floor(p.y), math.floor(p.z)]) - lo
        out = np.zeros((GX[1] - GX[0] + 1, GY[1] - GY[0] + 1, GZ[1] - GZ[0] + 1), np.float32)
        s0 = c + np.array([GX[0], GY[0], GZ[0]]); s1 = c + np.array([GX[1], GY[1], GZ[1]]) + 1
        a0 = np.maximum(s0, 0); a1 = np.minimum(s1, g.shape)
        if (a1 > a0).all():
            out[tuple(slice(a0[k] - s0[k], a1[k] - s0[k]) for k in range(3))] = g[tuple(slice(a0[k], a1[k]) for k in range(3))]
        return out.ravel()

    def obs(self):
        o = np.zeros((self.B, OBS_RUNNER), np.float32)
        for b in range(self.B):
            p, pl, k = self.p[b], self.plats[b], self.best[b]
            o[b, 0:3] = (p.vx * 3, p.vy * 3, p.vz * 3)
            o[b, 3] = p.on_ground
            o[b, 4] = p.jump_ticks / 10
            o[b, 5:7] = (math.sin(p.yaw), math.cos(p.yaw))
            for j, i in enumerate(range(k, k + 4)):
                cx, top, cz = pl[min(i, self.N)]
                o[b, 7 + 3 * j: 10 + 3 * j] = ((cx - p.x) / 5, (top - p.y), (cz - p.z) / 5)
            o[b, 19] = 1 - self.t / self.T
            o[b, 20:] = self.grid(b)
        return o

    def step(self, a):
        r = np.zeros(self.B, np.float32)
        for b in range(self.B):
            if self.done[b]: continue
            p, pl, k = self.p[b], self.plats[b], self.best[b]
            m, j, l, st = ACTIONS[a[b]]
            tx, _, tz = pl[min(k + 1, self.N)]
            p.yaw = math.atan2(-(tx - p.x), -(tz - p.z)) + LOOK[l]
            d0 = math.hypot(tx - p.x, tz - p.z)
            P.tick(p, self.solid[b], forward=int(m >= 2), back=int(m == 1), left=int(st == 1), right=int(st == 2), jump=j, sprint=int(m == 3))
            r[b] -= TICK_PEN
            if SHAPE: r[b] += SHAPE * (d0 - math.hypot(tx - p.x, tz - p.z)) / self.N
            i = self._on(b)
            if i > k:
                r[b] += (i - k) / self.N
                self.best[b] = i
            if self.best[b] == self.N:
                self.done[b] = True
            elif p.y < self.low[b] - 3:
                self.done[b] = True; self.fell[b] = True
        self.t += 1
        if self.t >= self.T: self.done[:] = True
        self.ret += r
        return r, self.done.copy()


def designer_obs(chosen, step, N, z):
    """chosen: [B, N] choice indices (-1 = not yet), step: int, z: [B, Z] noise."""
    B = chosen.shape[0]
    f = np.zeros((B, N, DES_SLOT), np.float32)
    for i in range(N):
        c = chosen[:, i]; m = c >= 0
        t = np.array([CHOICES[x] for x in np.where(m, c, 0)])
        f[:, i, 0] = m * t[:, 0] / 5; f[:, i, 1] = m * t[:, 1] / 2; f[:, i, 2] = m * t[:, 2]
        for k in (1, 2, 3): f[:, i, 2 + k] = m * (t[:, 3] == k)
        f[:, i, 6] = m
    s = np.zeros((B, N), np.float32); s[:, step] = 1
    return np.concatenate([f.reshape(B, -1), s, z], 1)


HELD_OUT_V6 = {   # v6 hand-made courses (no walls): head-hitter and low-ceiling parkour, (dz, dx, dy, feature)
    "headhitter_run": [(3, 0, 0, 3), (3, 0, 0, 3), (3, 0, 0, 2), (2, 1, 0, 3), (3, 0, 0, 3), (3, -1, 0, 2), (3, 0, 0, 3), (3, 0, 0, 0)],
    "headhitter_long": [(4, 0, 0, 3), (4, 1, 0, 3), (4, -1, 0, 3), (4, 0, 0, 3)] * 2,
    "low_ceiling_landing": [(3, 0, 0, 2), (3, 1, 0, 2), (3, -1, 0, 2), (2, 0, 1, 2)] * 2,
    "mixed": [(3, 1, 1, 0), (3, 0, 0, 2), (2, -2, 0, 3), (4, 0, -1, 3), (3, 2, 1, 0), (3, 0, 0, 3), (4, -1, -1, 2), (2, 0, 1, 2)],
}
HELD_OUT = {   # hand-made obstacle courses for v2 (dz, dx, dy, feature); v1 courses are added with feature 0
    "walls_straight": [(4, 0, 0, 1)] * 8,
    "walls_slalom": [(4, 1, 0, 1), (4, -1, 0, 1)] * 4,
    "headhitter_run": [(3, 0, 0, 3), (3, 0, 0, 3), (3, 0, 0, 2), (2, 1, 0, 3), (3, 0, 0, 3), (3, -1, 0, 2), (3, 0, 0, 3), (3, 0, 0, 0)],
    "mixed": [(4, 1, 1, 1), (3, 0, 0, 2), (2, -2, 0, 3), (4, 0, -1, 1), (3, 2, 1, 0), (3, 0, 0, 3), (5, -1, -1, 1), (2, 0, 1, 2)],
}

if NO_WALL: HELD_OUT = HELD_OUT_V6
