"""Check lab/pk_phys.py against Mineflayer's physics (mc/pk_ref.js) tick by tick on random parkour courses and control sequences."""
import json, math, random, subprocess, sys, os, tempfile
sys.path.insert(0, os.path.dirname(__file__))
import pk_phys as P

MC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minecraft")


def course(r):
    blocks, x, y, z = [], 0, 64, 0
    for dx in range(-1, 2):
        for dz in range(-1, 2): blocks.append([x + dx, y, z + dz])
    for _ in range(r.randint(3, 8)):
        z -= r.randint(1, 5); x += r.randint(-2, 2); y += r.choice([-1, 0, 0, 1])
        for _ in range(r.randint(1, 2)): blocks.append([x, y, z])
        if r.random() < 0.3: blocks.append([x + r.choice([-1, 1]), y + r.choice([1, 2]), z])   # obstacles / walls to bump into
    return blocks


def controls(r, n):
    out, cur = [], {}
    yaw = 0.0
    for _ in range(n):
        if r.random() < 0.15:
            cur = {k: int(r.random() < p) for k, p in (("forward", .8), ("back", .05), ("left", .15), ("right", .15), ("jump", .4), ("sprint", .7))}
        if r.random() < 0.1: yaw += r.uniform(-0.6, 0.6)
        out.append(dict(cur, yaw=yaw))
    return out


def run(seed, n=200):
    r = random.Random(seed)
    blocks = course(r)
    c = {"blocks": blocks, "start": [0.5, 65.0, 0.5], "yaw": 0.0, "controls": controls(r, n)}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(c, f)
    ref = [json.loads(l) for l in subprocess.run(["node", os.path.join(MC, "pk_ref.js"), f.name], capture_output=True, text=True, check=True).stdout.split()]
    os.unlink(f.name)
    solid = {tuple(b) for b in blocks}
    p = P.Player(*c["start"])
    worst, ground_bad = 0.0, 0
    for t, k in enumerate(c["controls"]):
        p.yaw = k["yaw"]
        P.tick(p, solid, k.get("forward", 0), k.get("back", 0), k.get("left", 0), k.get("right", 0), k.get("jump", 0), k.get("sprint", 0))
        mine = [p.x, p.y, p.z, p.vx, p.vy, p.vz, 1 if p.on_ground else 0]
        worst = max(worst, max(abs(a - b) for a, b in zip(mine[:6], ref[t][:6])))
        ground_bad += mine[6] != ref[t][6]
        if worst > 1e-9:
            return seed, t, worst, ground_bad, ref[t], mine
    return seed, None, worst, ground_bad, None, None


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    bad = 0
    for s in range(n):
        seed, t, worst, gb, ref, mine = run(s)
        if t is not None or gb:
            bad += 1
            print("MISMATCH seed", seed, "tick", t, "diff", worst, "ground mismatches", gb, "\n ref ", ref, "\n mine", mine)
            if bad >= 3: break
    print(f"{n} courses x 200 ticks checked, {bad} with differences")


def scripted(seed, n=400):
    """Closed-loop runner made in Python (aim at the next platform, sprint, jump near the edge); the same control
    sequence is then replayed in the JS reference. Covers ground running, sprint jumps, landings and edge bumps."""
    r = random.Random(seed)
    blocks, plats, x, y, z = [], [], 0, 64, 0
    for dx in range(-1, 2):
        for dz in range(-1, 2): blocks.append([dx, y, dz])
    for _ in range(10):
        z -= r.randint(2, 5); x += r.randint(-1, 1); y += r.choice([-1, 0, 0, 1])
        blocks.append([x, y, z]); plats.append((x + .5, y + 1, z + .5))
    solid = {tuple(b) for b in blocks}
    p = P.Player(0.5, 65.0, 0.5); ctl = []; i = 0
    for _ in range(n):
        if i < len(plats) and abs(p.x - plats[i][0]) < .35 and abs(p.z - plats[i][2]) < .35 and p.on_ground: i += 1
        tx, _, tz = plats[min(i, len(plats) - 1)]
        yaw = math.atan2(-(tx - p.x), -(tz - p.z))   # prismarine yaw: 0 faces -z
        dist = math.hypot(tx - p.x, tz - p.z)
        k = dict(forward=1, sprint=int(r.random() < .9), jump=int(dist > 1.2 and r.random() < .5), yaw=yaw,
                 left=int(r.random() < .05), right=int(r.random() < .05))
        ctl.append(k)
        P.tick(p, solid, k["forward"], 0, k["left"], k["right"], k["jump"], k["sprint"])
    c = {"blocks": blocks, "start": [0.5, 65.0, 0.5], "yaw": 0.0, "controls": ctl}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(c, f)
    ref = [json.loads(l) for l in subprocess.run(["node", os.path.join(MC, "pk_ref.js"), f.name], capture_output=True, text=True, check=True).stdout.split()]
    os.unlink(f.name)
    p = P.Player(0.5, 65.0, 0.5); st = dict(ground=0, jumps=0, landings=0, hcol=0, reached=0); was = False
    for t, k in enumerate(ctl):
        p.yaw = k["yaw"]; g0 = p.on_ground; vy0 = p.vy
        P.tick(p, solid, k["forward"], 0, k["left"], k["right"], k["jump"], k["sprint"])
        mine = [p.x, p.y, p.z, p.vx, p.vy, p.vz, 1 if p.on_ground else 0]
        d = max(abs(a - b) for a, b in zip(mine[:6], ref[t][:6]))
        if d > 1e-9 or mine[6] != ref[t][6]:
            return seed, t, d, st
        st["ground"] += p.on_ground; st["jumps"] += g0 and p.vy > 0.3; st["landings"] += p.on_ground and not was; st["hcol"] += p.hcol
        was = p.on_ground
    st["reached"] = i
    return seed, None, 0.0, st
