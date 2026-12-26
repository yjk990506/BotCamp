"""Film parkour scenes on the real server for the video (the Flashback client records everything meanwhile; cameras are added later).
Each scene = one course: the maker's course appears block by block on every lane, then the runners (one per lane, each a trained
policy driving its own Mineflayer bot through mc/pk_real.js, all stepped together) run it. Physics is the bots' own (verified equal to
the simulator), the policy only chooses keys.
usage: RCON_PW=... python pk_film.py <plan.json> <out_dir>
plan: [{"tag": "r1", "ckpt": "runs/pk6/pairedH_s1/ckpt/it0000.pt", "course_seed": 3, "course_k": 0,   # course k of that ckpt's designer
        "course": [[dz, dx, dy, feat], ...] (instead of the designer),
        "lanes": [["Bot01", "<ckpt>", "prot"], ["Bot02", "<ckpt>", "anta"]], "seed": 1}, ...]
writes <out_dir>/<tag>.json per scene: course, block times, per lane the bot's world position every step with wall time."""
import sys, os, json, math, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the training code lives one folder up
os.environ.setdefault("PK_ENV", "pk_env2"); os.environ.setdefault("PK_NO_WALL", "1")
import numpy as np, torch
import pk_train as T
E = T.set_env("pk_env2")
from pk_train import Agent
from pk_eval import designer_courses
from pk_rcon import Rcon

torch.set_num_threads(1)
X0, Y0, Z0 = int(os.environ.get("F_X", 20000)), int(os.environ.get("F_Y", 312)), int(os.environ.get("F_Z", -1200))   # lane-0 pad centre block
LANE = int(os.environ.get("F_LANE", 16)); OY = Y0 - 64
SET = dict(pad="smooth_quartz", plat="orange_concrete", fin="gold_block", ceil=os.environ.get("F_CEIL", "yellow_concrete"))
CENTRE = {"Bot01": "red_concrete", "Bot02": "cyan_concrete", "Bot04": "lime_concrete"}
H = os.environ.get("BOTCAMP_HOME", os.path.expanduser("~/botcamp"))   # working folder: lab/ (this project), mc/ (server, client, node_modules)
plan, outd = json.load(open(sys.argv[1])), sys.argv[2]; os.makedirs(outd, exist_ok=True)
rc = Rcon()
booth = []
last_course = None
rc(f"fill {X0 - 9} {OY + 66} {Z0 - 2} {X0 - 5} {OY + 67} {Z0 + 2} air")   # old fixed booth (left of lane 0) of earlier sessions at the same site
time.sleep(float(os.environ.get("F_WARM", 15)))   # let the client light the new area before the first scene (first-scene bots looked black)
_ck = {}


def ckpt(path):
    if path not in _ck: _ck[path] = torch.load(path, weights_only=False)
    return _ck[path]


def runner(path, role):
    a = Agent(E.OBS_RUNNER, len(E.ACTIONS)); a.load_state_dict(ckpt(path)[role]); return a


def designer_course(path, seed, k):
    d = ckpt(path); a = d["args"]; des = Agent(a["N"] * E.DES_SLOT + a["N"] + a["Z"], len(E.CHOICES)); des.load_state_dict(d["des"])
    torch.manual_seed(seed); return [int(c) for c in designer_courses(des, a, k + 1, seed=seed)[k]]


procs = {}


def bot_proc(name, lane):
    if name not in procs:
        env = dict(os.environ, NODE_PATH=f"{H}/mc/node_modules", P_BOT=name, P_X=str(X0 + lane * LANE), P_Y=str(Y0), P_Z=str(Z0), P_NOBUILD="1")
        procs[name] = subprocess.Popen(["node", f"{H}/mc/pk_real.js"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    return procs[name]


def send(p, m): p.stdin.write(json.dumps(m) + "\n"); p.stdin.flush()


def recv(p):
    line = p.stdout.readline()
    if not line: raise RuntimeError("pk_real.js ended")
    r = json.loads(line)
    if "error" in r: raise RuntimeError(r["error"])
    return r


placed = []


def build(course, nl):
    """clear the last course, then place pads at once and the course block by block on every lane (the maker 'building')"""
    # 1. pads first (same cells every course) and the runners onto them, 2. then the old course disappears (nobody is left standing on it)
    for lane in range(nl):
        name = plan_lanes[lane][0]
        for x in (-1, 0, 1):
            for z in (-1, 0, 1): rc(f"setblock {X0 + lane * LANE + x} {OY + 64} {Z0 + z} {CENTRE.get(name, 'red_concrete') if (x, z) == (0, 0) else SET['pad']}")
    for li, (name, _, _) in enumerate(plan_lanes):
        send(bot_proc(name, li), {"cmd": "course", "blocks": []}); recv(bot_proc(name, li))
    padcells = {(X0 + lane * LANE + x, OY + 64, Z0 + z) for lane in range(nl) for x in (-1, 0, 1) for z in (-1, 0, 1)}
    for b in placed:
        if b not in padcells: rc(f"setblock {b[0]} {b[1]} {b[2]} air")
    placed.clear()
    plats, solid, feats = E.build(course, with_feats=True)
    ceil = {c for _, cells in feats for c in cells}
    cells = sorted(solid - ceil)
    last = max(cells, key=lambda b: -b[2] * 1000 + b[1])   # furthest platform
    pad = [b for b in cells if b[1] == 64 and -1 <= b[0] <= 1 and -1 <= b[2] <= 1]
    tb = []
    def put(x, y, z, blk, lane):
        w = (X0 + lane * LANE + x, OY + y, Z0 + z); rc(f"setblock {w[0]} {w[1]} {w[2]} {blk}"); placed.append(w)
    for lane in range(nl):
        name = plan_lanes[lane][0]
        for (x, y, z) in pad: put(x, y, z, CENTRE.get(name, "red_concrete") if (x, z) == (0, 0) else SET["pad"], lane)
    time.sleep(0.6)
    # platform by platform in course order; a ceiling block appears right after the block it hangs over (3 above it)
    ceil_left = set(ceil)
    def ceilings_over(base):
        for c in sorted(ceil_left):
            if (c[0], c[1] - 3, c[2]) == base:
                for lane in range(nl): put(*c, SET["ceil"], lane)
                ceil_left.discard(c)
    for b0 in pad: ceilings_over(b0)
    px, py, pz = 0, 64, -1
    for i, c in enumerate(course):
        dz, dx, dy, f = E.CHOICES[c]; px, py, pz = px + dx, py + dy, pz - dz
        tb.append(time.time())
        for lane in range(nl): put(px, py, pz, SET["fin"] if (px, py, pz) == last else SET["plat"], lane)
        ceilings_over((px, py, pz)); time.sleep(0.25)
    for c in sorted(ceil_left):
        for lane in range(nl): put(*c, SET["ceil"], lane)
    return plats, solid, tb


for sc in plan:
    plan_lanes = sc["lanes"]; nl = len(plan_lanes)
    course = [E.CHOICES.index(tuple(c)) for c in sc["course"]] if "course" in sc else designer_course(sc["ckpt"], sc.get("course_seed", 1), sc.get("course_k", 0))
    torch.manual_seed(sc.get("seed", 1))
    # MAKER stands at the finish: centred between the lanes, past the furthest platform (visible from the chase cameras, blocks nobody)
    pl_, so_ = E.build(course)[:2]; zfin = min(p_[2] for p_ in pl_); ytop = max(p_[1] for p_ in pl_)
    if not (sc.get("reuse") and course == last_course):
      for b_ in booth: rc(f"setblock {b_[0]} {b_[1]} {b_[2]} air")
    bx_ = X0 + (nl - 1) * LANE // 2 if nl > 1 else X0 + 6; bz_ = Z0 + int(math.floor(zfin)) - 4; by_ = OY + int(ytop)   # block under MAKER's feet
    booth = [(bx_ + dx, by_ - 1, bz_ + dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1)]
    for b_ in booth: rc(f"setblock {b_[0]} {b_[1]} {b_[2]} ochre_froglight")
    rc(f"tp Bot03 {bx_ + 0.5} {by_} {bz_ + 0.5} 0 15")   # facing the runners (+z)
    maker_at = [bx_ + 0.5, by_, bz_ + 0.5]
    t_pre = None
    if sc.get("pre_hold"):   # cast portraits: everyone stands on a bare start (pads only, old course removed after they are on their pads)
        for li, (name, _, _) in enumerate(plan_lanes):
            for x in (-1, 0, 1):
                for z in (-1, 0, 1):
                    w_ = (X0 + li * LANE + x, OY + 64, Z0 + z); rc(f"setblock {w_[0]} {w_[1]} {w_[2]} {CENTRE.get(name, 'red_concrete') if (x, z) == (0, 0) else SET['pad']}")
            send(bot_proc(name, li), {"cmd": "course", "blocks": []}); recv(bot_proc(name, li))
        padcells = {(X0 + li * LANE + x, OY + 64, Z0 + z) for li in range(nl) for x in (-1, 0, 1) for z in (-1, 0, 1)}
        for bb in placed:
            if bb not in padcells: rc(f"setblock {bb[0]} {bb[1]} {bb[2]} air")
        placed[:] = [bb for bb in placed if bb in padcells]
        t_pre = time.time(); time.sleep(sc["pre_hold"])
    if sc.get("reuse") and course == last_course:   # time-lapse: same course again, no rebuilding; runners back to their pads
        for li, (name, _, _) in enumerate(plan_lanes):
            send(bot_proc(name, li), {"cmd": "course", "blocks": []}); recv(bot_proc(name, li))
        t_build0 = t_build1 = time.time(); plats, solid = E.build(course)[:2]; tb = []
    else:
        t_build0 = time.time(); plats, solid, tb = build(course, nl); t_build1 = time.time()
    last_course = list(course)
    lanes = []
    for li, (name, path, role) in enumerate(plan_lanes):
        p = bot_proc(name, li); pol = runner(path, role); R = E.Runs([course])
        send(p, {"cmd": "course", "blocks": []}); s = recv(p)
        lanes.append(dict(name=name, path=path, role=role, p=p, pol=pol, R=R, s=s, frames=[], done=False))
    t_ready = time.time(); time.sleep(sc.get("hold", 1.0))   # "hold": seconds the runners stand on their pads before the start (cast portraits)
    t_run0 = time.time()
    while not all(L["done"] for L in lanes):
        act = [L for L in lanes if not L["done"]]
        for L in act:
            R, s = L["R"], L["s"]; pl = R.p[0]
            pl.x, pl.y, pl.z, pl.vx, pl.vy, pl.vz, pl.on_ground, pl.jump_ticks = s["x"], s["y"], s["z"], s["vx"], s["vy"], s["vz"], s["on"], s["jt"]
            with torch.no_grad():
                a = int(torch.distributions.Categorical(logits=L["pol"].pi(torch.tensor(R.obs()))).sample()[0])
            m, j, l, st = E.ACTIONS[a]
            tx, _, tz = R.plats[0][min(R.best[0] + 1, R.N)]
            L["yaw"] = math.atan2(-(tx - pl.x), -(tz - pl.z)) + E.LOOK[l]
            send(L["p"], {"cmd": "step", "forward": int(m >= 2), "back": int(m == 1), "jump": j, "sprint": int(m == 3), "left": int(st == 1), "right": int(st == 2), "yaw": L["yaw"]})
        for L in act:
            s = recv(L["p"]); L["s"] = s; R = L["R"]; pl = R.p[0]
            pl.x, pl.y, pl.z = s["x"], s["y"], s["z"]; pl.on_ground = s["on"]; pl.yaw = L["yaw"]
            i = R._on(0)
            if i > R.best[0]: R.best[0] = i
            R.t += 1
            L["frames"].append([round(s["tw"], 3), round(s["x"], 3), round(s["y"], 3), round(s["z"], 3), int(R.best[0]), int(s["on"])])
            if R.best[0] == R.N or pl.y < R.low[0] - 3 or R.t >= R.T:
                L["done"] = True; L["t_end"] = s["tw"]; send(L["p"], {"cmd": "stop"}); recv(L["p"])
    time.sleep(1.5)
    out = dict(tag=sc["tag"], course=[list(E.CHOICES[c]) for c in course], origin=[X0, OY, Z0], lane=LANE, t_build0=t_build0, t_build1=t_build1, t_blocks=tb,
               t_ready=t_ready, t_pre=t_pre, t_run0=t_run0, maker_at=maker_at, plats=[list(p) for p in plats],
               lanes=[dict(name=L["name"], path=L["path"], role=L["role"], reached=int(L["R"].best[0]), finished=bool(L["R"].best[0] == L["R"].N),
                           fell=bool(L["R"].best[0] < L["R"].N and L["R"].p[0].y < L["R"].low[0] - 3), t_end=L["t_end"], frames=L["frames"]) for L in lanes])
    json.dump(out, open(f"{outd}/{sc['tag']}.json", "w"))
    print(sc["tag"], [(L["name"], int(L["R"].best[0])) for L in lanes], f"{time.time() - t_build0:.1f}s", flush=True)
for p in procs.values(): p.stdin.close()
for b in placed: rc(f"setblock {b[0]} {b[1]} {b[2]} air")
print("FILM_DONE", flush=True)
