"""Parkour course + runner environment for the course-maker vs runner project (Mineflayer physics copy in pk_phys.py).

Course: a 3x3 start pad at (0, 64, 0), then N single blocks. Platform i is placed relative to platform i-1 by a designer
choice (forward dz 1..5 toward -z, side dx -2..2, height dy -1..1) = 75 choices. Runner: one decision per game tick:
move (none / back / walk / sprint) x jump (0/1) x look (bearing to the next platform -20, 0, +20 degrees) = 24 actions.
Reward: +1/N for each platform reached for the first time (skipping counts), -0.0005 per tick. The run ends on the last
platform, on a fall (3 blocks below the lowest platform) or after T ticks.
"""
import math
import numpy as np
import pk_phys as P

DZ = (1, 2, 3, 4, 5)
DX = (-2, -1, 0, 1, 2)
DY = (-1, 0, 1)
CHOICES = [(dz, dx, dy) for dz in DZ for dx in DX for dy in DY]          # 75
MOVES = ("none", "back", "walk", "sprint")
LOOK = (-0.35, 0.0, 0.35)
ACTIONS = [(m, j, l) for m in range(4) for j in (0, 1) for l in range(3)]  # 24
TICK_PEN = 0.0005
OBS_RUNNER = 20
DES_SLOT = 4


def build(choices):
    """choices: list of indices into CHOICES -> platform centres [(cx, top, cz)], solid block set."""
    solid = {(x, 64, z) for x in (-1, 0, 1) for z in (-1, 0, 1)}
    x, y, z = 0, 64, -1          # placement starts from the front row of the pad
    plats = [(0.5, 65.0, 0.5)]
    for c in choices:
        dz, dx, dy = CHOICES[c]
        x, y, z = x + dx, y + dy, z - dz
        solid.add((x, y, z))
        plats.append((x + 0.5, y + 1.0, z + 0.5))
    return plats, solid


class Runs:
    """B runners, one per course, stepped together. Each course is run once from the start pad."""

    def __init__(self, courses, T=None):
        self.B = len(courses)
        self.N = len(courses[0])
        self.T = T or 40 + 30 * self.N
        self.plats, self.solid = zip(*[build(c) for c in courses])
        self.low = np.array([min(p[1] for p in pl) for pl in self.plats])
        self.p = [P.Player(0.5, 65.0, 0.5, 0.0) for _ in range(self.B)]
        for p in self.p: p.on_ground = True
        self.best = np.zeros(self.B, int)          # highest platform index reached
        self.done = np.zeros(self.B, bool)
        self.t = 0
        self.ret = np.zeros(self.B)
        self.fell = np.zeros(self.B, bool)

    def _on(self, b):
        """index of the platform runner b stands on (footprint overlap), or -1"""
        p = self.p[b]
        if not p.on_ground: return -1
        for i in range(len(self.plats[b]) - 1, -1, -1):
            cx, top, cz = self.plats[b][i]
            w = 1.8 if i == 0 else 0.8
            if abs(p.y - top) < 1e-6 and abs(p.x - cx) < w and abs(p.z - cz) < w:
                return i
        return -1

    def obs(self):
        o = np.zeros((self.B, OBS_RUNNER), np.float32)
        for b in range(self.B):
            p, pl, k = self.p[b], self.plats[b], self.best[b]
            o[b, 0:3] = (p.vx * 3, p.vy * 3, p.vz * 3)
            o[b, 3] = p.on_ground
            o[b, 4] = p.jump_ticks / 10
            o[b, 5:7] = (math.sin(p.yaw), math.cos(p.yaw))
            for j, i in enumerate(range(k, k + 4)):          # current platform and the next three (repeat the last)
                cx, top, cz = pl[min(i, self.N)]
                o[b, 7 + 3 * j: 10 + 3 * j] = ((cx - p.x) / 5, (top - p.y), (cz - p.z) / 5)
            o[b, 19] = 1 - self.t / self.T
        return o

    def step(self, a):
        r = np.zeros(self.B, np.float32)
        for b in range(self.B):
            if self.done[b]: continue
            p, pl, k = self.p[b], self.plats[b], self.best[b]
            m, j, l = ACTIONS[a[b]]
            tx, _, tz = pl[min(k + 1, self.N)]
            p.yaw = math.atan2(-(tx - p.x), -(tz - p.z)) + LOOK[l]
            P.tick(p, self.solid[b], forward=int(m >= 2), back=int(m == 1), jump=j, sprint=int(m == 3))
            r[b] -= TICK_PEN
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
    f = np.zeros((B, N, 4), np.float32)
    for i in range(N):
        c = chosen[:, i]
        m = c >= 0
        dzs = np.array([CHOICES[x][0] for x in np.where(m, c, 0)])
        dxs = np.array([CHOICES[x][1] for x in np.where(m, c, 0)])
        dys = np.array([CHOICES[x][2] for x in np.where(m, c, 0)])
        f[:, i] = np.stack([m * dzs / 5, m * dxs / 2, m * dys, m], 1)
    s = np.zeros((B, N), np.float32); s[:, step] = 1
    return np.concatenate([f.reshape(B, -1), s, z], 1)
