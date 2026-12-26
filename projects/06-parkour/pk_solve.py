"""Search-based solver for parkour courses (pk_env courses, pk_phys physics) = a lower bound on which courses can be finished.
Platform by platform, from every kept landing state try a family of techniques: optional back-up (0/3/6 ticks), sprint toward
the next platform with a look offset, jump on tick j (0..15), air strafe none/left/right. A try succeeds when the runner stands
on the next platform. Up to --beam distinct landing states are kept per platform. Within the time limit of the game (40 + 30 N ticks).
Usage: python pk_solve.py --n 512 --seed 0 --out solve.json      (random courses, same generator as pk_eval)
"""
import argparse, copy, itertools, json, math
import numpy as np
import os, importlib
E = importlib.import_module(os.environ.get("PK_ENV", "pk_env"))
import pk_phys as P


def on_plat(p, plat, first):
    cx, top, cz = plat; w = 1.8 if first else 0.8
    return p.on_ground and abs(p.y - top) < 1e-6 and abs(p.x - cx) < w and abs(p.z - cz) < w


def try_jump(p0, solid, target, low, back, dyaw, j, strafe, limit=45):
    p = copy.copy(p0); tx, _, tz = target; t = 0
    for _ in range(back):
        p.yaw = math.atan2(-(tx - p.x), -(tz - p.z))
        P.tick(p, solid, back=1); t += 1
    for k in range(limit):
        p.yaw = math.atan2(-(tx - p.x), -(tz - p.z)) + dyaw
        P.tick(p, solid, forward=1, sprint=1, jump=int(k >= j), left=int(strafe < 0 and k > j), right=int(strafe > 0 and k > j)); t += 1
        if on_plat(p, target, False): return p, t
        if p.y < low - 3: return None, t
    return None, t


def solve(course, beam=3):
    plats, solid = E.build(course); low = min(pl[1] for pl in plats); N = len(course); budget = 40 + 30 * N
    start = P.Player(0.5, 65.0, 0.5, 0.0); start.on_ground = True
    states = [(start, 0)]
    for i in range(1, N + 1):
        found = []
        for p0, used in states:
            for back, dyaw, j, st in itertools.product((0, 3, 6), (0.0, -0.15, 0.15, -0.3, 0.3) + ((-0.5, 0.5, -0.7, 0.7) if E.__name__ == "pk_env2" else ()), range(16), (0, -1, 1)):
                p, t = try_jump(p0, solid, plats[i], low, back, dyaw, j, st)
                if p is not None and used + t <= budget:
                    key = (round(p.x, 1), round(p.z, 1), round(p.vx, 2), round(p.vz, 2))
                    if all(key != k for k, _, _ in found):
                        found.append((key, p, used + t))
                    if len(found) >= beam: break
            if len(found) >= beam: break
        if not found: return False, i - 1
        found.sort(key=lambda f: f[2]); states = [(p, u) for _, p, u in found[:beam]]
    return True, N


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=512); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--parts", type=int, default=1); ap.add_argument("--out", default="solve.json")
    A = ap.parse_args()
    np.random.seed(A.seed)
    rnd = [list(np.random.randint(len(E.CHOICES), size=8)) for _ in range(A.n)]   # same courses as pk_eval's random_512 (seed 0)
    res = {}
    for k in range(A.part, A.n, A.parts):
        ok, reached = solve([int(c) for c in rnd[k]]); res[k] = [ok, reached]
    json.dump(res, open(A.out, "w"))
