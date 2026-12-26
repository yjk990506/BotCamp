"""Run a trained parkour runner on the REAL Minecraft server (mc/pk_real.js) and check it against the simulator.
For each course: the policy plays closed-loop on the real server (its observation is built from the real bot's state),
every action is logged, then the same action sequence is replayed open-loop in the simulator (pk_phys) and the two
trajectories are compared tick by tick.
usage: python pk_real_play.py <run_dir> <out.json> [courses] [seed]   (demo server running, RCON_PW set)
Courses come from the run's own designer (PAIRED) or are random (DR/SFL)."""
import sys, os, json, math, subprocess, time
import numpy as np, torch
import pk_phys as P
from pk_eval import load, designer_courses, E   # E follows PK_ENV (pk_env = v1, pk_env2 = obstacles + strafe)

run, outp = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
prot, des, a, ck = load(run)
courses = designer_courses(des, a, n, seed=seed) if a["mode"] == "paired" else [list(np.random.randint(len(E.CHOICES), size=a["N"])) for _ in range(n)]
if os.environ.get("PK_COURSE"):   # a fixed course (list of (dz, dx, dy)) for every run, e.g. the one built for preview filming
    courses = [[E.CHOICES.index(tuple(t) + (0,) * (len(E.CHOICES[0]) - len(t))) for t in json.loads(os.environ["PK_COURSE"])]] * n
MC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minecraft")
env = dict(os.environ, NODE_PATH=os.path.join(MC, "node_modules"))
p = subprocess.Popen(["node", os.path.join(MC, "pk_real.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)


def call(m):
    p.stdin.write(json.dumps(m) + "\n"); p.stdin.flush(); line = p.stdout.readline()
    if not line: raise RuntimeError("pk_real.js ended")
    r = json.loads(line)
    if "error" in r: raise RuntimeError(r["error"])
    return r


res = []
for ci, c in enumerate(courses):
    c = [int(x) for x in c]
    R = E.Runs([c])                      # used for observations, platform bookkeeping and rewards; its player is overwritten by the real state
    plats, solid = R.plats[0], R.solid[0]
    s = call({"cmd": "course", "blocks": sorted(solid)})
    pl = R.p[0]
    def sync(s):
        pl.x, pl.y, pl.z, pl.vx, pl.vy, pl.vz, pl.on_ground, pl.jump_ticks = s["x"], s["y"], s["z"], s["vx"], s["vy"], s["vz"], s["on"], s["jt"]
    sync(s); start = dict(s); acts, real, late = [], [], 0; t_start = time.time()
    Rs = E.Runs([c]); obs_dev, synced = 0.0, True      # twin simulator run with the same decisions: observations must agree until a catch-up tick
    q0 = Rs.p[0]; q0.x, q0.y, q0.z, q0.vx, q0.vy, q0.vz, q0.on_ground, q0.jump_ticks = s["x"], s["y"], s["z"], s["vx"], s["vy"], s["vz"], s["on"], s["jt"]   # same start state (a standing player has vy -0.0784)
    while not R.done[0]:
        o = R.obs()
        if synced and not Rs.done[0]:
            dv = np.abs(o - Rs.obs())[0]
            if dv.max() > 1e-6 and os.environ.get("PK_DEBUG"): print("  obs diff t", R.t, "idx", np.where(dv > 1e-6)[0].tolist(), "real", o[0][dv > 1e-6].tolist(), "sim", Rs.obs()[0][dv > 1e-6].tolist(), flush=True)
            obs_dev = max(obs_dev, float(dv.max()))
        with torch.no_grad():
            act = int(torch.distributions.Categorical(logits=prot.pi(torch.tensor(o))).sample()[0])
        if synced and not Rs.done[0]: Rs.step(np.array([act]))
        m, j, l, st = (tuple(E.ACTIONS[act]) + (0,))[:4]
        tx, _, tz = plats[min(R.best[0] + 1, R.N)]
        yaw = math.atan2(-(tx - pl.x), -(tz - pl.z)) + E.LOOK[l]
        t0 = time.time()
        nx = plats[min(R.best[0] + 1, R.N)]
        s = call({"cmd": "step", "forward": int(m >= 2), "back": int(m == 1), "jump": j, "sprint": int(m == 3), "left": int(st == 1), "right": int(st == 2), "yaw": yaw, "next": list(nx)})
        late += len(s["ticks"]) != 1        # Mineflayer ran a catch-up tick (or none) for this decision
        if len(s["ticks"]) != 1: synced = False
        for k in s["ticks"]:                 # every real physics tick with the inputs it actually used
            acts.append(k["c"]); real.append([k["s"]["x"], k["s"]["y"], k["s"]["z"], k["s"]["on"]])
        sync(s); pl.yaw = yaw                # the simulator's observation includes the yaw used on the last tick
        # bookkeeping exactly as Runs.step, but with the real position
        i = R._on(0)
        if i > R.best[0]: R.best[0] = i
        R.t += 1
        if R.best[0] == R.N or pl.y < R.low[0] - 3 or R.t >= R.T: R.done[0] = True
    # open-loop replay of the same inputs in the simulator from the same start state
    q = P.Player(start["x"], start["y"], start["z"], 0.0); q.on_ground = start["on"]; q.vx, q.vy, q.vz = start["vx"], start["vy"], start["vz"]
    worst, first_bad, sim = 0.0, None, []
    for t, (fw, bk, j, sp, yaw, lf, rt) in enumerate(acts):
        q.yaw = yaw; P.tick(q, solid, forward=fw, back=bk, left=lf, right=rt, jump=j, sprint=sp)
        d = math.dist((q.x, q.y, q.z), real[t][:3]); sim.append([q.x, q.y, q.z, q.on_ground])
        worst = max(worst, d)
        if first_bad is None and (d > 1e-3 or q.on_ground != real[t][3]): first_bad = t
    res.append({"t0": t_start, "t1": time.time(), "course": c, "reached_real": int(R.best[0]), "N": R.N, "ticks": len(acts), "late_steps": late, "max_dev": worst, "first_dev_tick": first_bad,
                "obs_dev": obs_dev, "acts": acts, "real": real, "sim": sim})
    print(f"course {ci}: real reached {R.best[0]}/{R.N} in {len(acts)} ticks | sim replay max deviation {worst:.4f} m, first >1 mm at tick {first_bad} | decisions with !=1 tick {late} | obs deviation vs twin sim {obs_dev:.2e}", flush=True)
    json.dump(res, open(outp, "w"))
call({"cmd": "clear"}); p.stdin.close(); p.wait(timeout=30)
