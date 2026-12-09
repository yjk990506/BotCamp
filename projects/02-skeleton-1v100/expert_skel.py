"""Scripted expert for 1 bot vs 100 skeletons (sword kit), and a runner that measures it and records demonstrations.

The expert maps the env observation (exactly the PPO obs vector of games/mcskel.py, kit "sword") to the 4 action heads PPO uses:
move (7), jump (2), turn (5), use (3: 0 none, 1 melee, 2 shield). Its only memory is its own action history (steps since its last
melee press = the attack charge the env computes, and how long the shield has been up). It sees nothing outside the obs.

Needs the Minecraft servers running:
  python expert_skel.py --games 100 --out runs/expert_eval/v1 --variants v1          # measure (each arena plays a fixed number of games)
  python expert_skel.py --record runs/expert_demos --variants v4c --minutes 120       # record demos as .npz shards
"""
import argparse, csv, json, math, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from games.mcskel import Mcskel, N_MOVE, N_JUMP, N_TURN  # noqa: E402

MOVES = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1)]   # (forward, strafe right) as in skel_env.js
TURNS = [-0.5, -0.17, 0.0, 0.17, 0.5]                                  # yaw change; + = turn left
USE_NONE, USE_MELEE, USE_SHIELD = 0, 1, 2                              # head indices (kit sword: env uses 0 / 1 / 6)
KZ, KA = 8, 6
SURV_SKEL = 0.01
OBS_DIM = 97

# expert versions: every number that was tuned by measurement is here
VARIANTS = {
    # v1: chase the nearest skeleton, hit at full charge when it is under the crosshair, shield up near skeletons otherwise
    "v1": dict(cd=7, reach=3.0, lat=0.3, near=2.6, far_shield=5.0, back=1.6, low_hp=0.0, shield_walk=False),
    # v2: run to the nearest corner first (all skeletons then in front, where the shield blocks), shield up there, hit what comes in reach,
    # step out only after skeletons within `chase` blocks
    # diagnostics (not experts): stand still facing the nearest skeleton, never attack; shield always up / never up
    "d_shield": dict(cd=10**9, reach=3.0, lat=0.3, near=99.0, far_shield=99.0, back=0.0, low_hp=0.0, shield_walk=True),
    "d_none": dict(cd=10**9, reach=3.0, lat=0.3, near=99.0, far_shield=0.0, back=0.0, low_hp=0.0, shield_walk=True),
    # v3: never shield (a raised shield slows the bot to a walk); keep moving: chase, and circle the target instead of standing
    "v3a": dict(cd=7, reach=3.0, lat=0.3, near=2.6, far_shield=0.0, back=1.6, low_hp=0.0, shield_walk=False, orbit="side"),
    "v3b": dict(cd=7, reach=3.0, lat=0.3, near=2.6, far_shield=0.0, back=1.6, low_hp=0.0, shield_walk=False, orbit="diag"),
    "v1o": dict(cd=7, reach=3.0, lat=0.3, near=2.6, far_shield=5.0, back=1.6, low_hp=0.0, shield_walk=False, orbit="side"),
    # v4: escape to a corner, hold it with the shield while the skeletons shoot each other, hunt when few are left
    "v4": dict(phased=True, cd=7, reach=3.0, lat=0.3, near=2.6, back=1.6, far_shield=5.0, wall_r=12.0, corner_r=16.0, hold_chase=3.5, hunt_alive=30, escape_hit=True),
    # v4c = the teacher used for the video: v4 with hunt_alive 15 and a tighter corner (corner_r 17)
    "v4c": dict(phased=True, cd=7, reach=3.0, lat=0.3, near=2.6, back=1.6, far_shield=5.0, wall_r=12.0, corner_r=17.0, hold_chase=3.5, hunt_alive=15, escape_hit=True),
    # k1 (textbook kiting, no need to clear): face the nearest skeleton, shield up between swings and whenever an
    # arrow is coming, drop it only for a full-charge hit in reach; turn toward an incoming arrow that is outside the shield's front
    "k1": dict(kite=True, cd=7, reach=3.0, lat=0.3, near=2.4, back=1.6, threat_t=8.0, threat_miss=1.2, front=1.2, shield_far=8.0),
    # k2: k1 that does not drop the shield to swing while an arrow is about to arrive; k3: k2 that first backs onto the wall and only
    # steps out for skeletons within `chase` blocks
    "k2": dict(kite=True, cd=7, reach=3.0, lat=0.3, near=2.4, back=1.6, threat_t=8.0, threat_miss=1.2, front=1.2, shield_far=8.0, swing_safe=6.0),
    "k3": dict(kite=True, cd=7, reach=3.0, lat=0.3, near=2.4, back=1.6, threat_t=8.0, threat_miss=1.2, front=1.2, shield_far=8.0, swing_safe=6.0, wall_r=11.0, chase=4.0),
    "v2": dict(cd=7, reach=3.0, lat=0.3, near=2.6, far_shield=99.0, back=1.6, low_hp=0.0, shield_walk=True, home="corner", home_r=15.0, chase=4.0),
}


def parse(o):
    o = np.asarray(o, np.float32)
    zs = []
    for k in range(KZ):
        a, r, d, dy, p = o[18 + 5 * k: 23 + 5 * k]
        if p > 0.5: zs.append((a * 16, r * 16, d * 16, dy * 4))
    ar = []
    for k in range(KA):
        la, lr, h, va, vr, p = o[60 + 6 * k: 66 + 6 * k]
        if p > 0.5: ar.append((la * 16, lr * 16, h * 4, va, vr))
    return dict(hp=o[0] * 20, pos=(o[15] * 12, o[16] * 12), zs=zs, ar=ar, shield=o[12] > 0.5, alive=o[58] * 100)


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def move_toward(ax, rx, turn):
    """desired direction (ahead, right) in the bot's frame before the turn -> MOVES index after the turn (0 = stand)."""
    if math.hypot(ax, rx) < 1e-6: return 0
    phi = wrap(math.atan2(rx, ax) + TURNS[turn])
    best, bd = 0, 9.0
    for k, (f, s) in enumerate(MOVES):
        if f == 0 and s == 0: continue
        dd = abs(wrap(phi - math.atan2(s, f)))
        if dd < bd: bd, best = dd, k
    return best


class Expert:
    def __init__(self, name, p):
        self.name, self.p = name, p
        self.reset()

    def reset(self):
        self.reached = False   # v4: reached the wall this episode
        self.phase = -1        # v4: phase of the last action (0 escape, 1 hold corner, 2 hunt; -1 not a phased expert)
        self.jump_t = 0        # v5 crit: steps since the jump for a critical hit began
        self.since = 99    # steps since the last melee press (env: lastSwing = -99 at reset)
        self.sh_up = 0     # steps the shield has been up

    def charge(self):
        """attack charge exactly as skel_env.js computes it for a press now: min(1, (steps*2 + 0.5) / 12.5)."""
        return min(1.0, (self.since * 2 + 0.5) / 12.5)

    def act(self, o):
        if self.p.get("kite"):
            return self.act_kite(o)
        if self.p.get("phased"):
            return self.act_phased(o)
        p, s = self.p, parse(o)
        zs = s["zs"]
        px, pr = s["pos"]; dist = math.hypot(px, pr)          # own position from the arena centre, in the bot's frame
        charged = self.since >= p["cd"]
        home = p.get("home")                                    # None: chase anywhere; "corner": fight from a corner
        if home == "corner":
            at_home = dist > p["home_r"]
        if not zs:
            act = [move_toward(px, pr, 2) if home == "corner" and not at_home else 0, 0, 2, USE_NONE]
        else:
            a, r, d, _ = zs[0]
            dy = -math.atan2(r, a)                                   # yaw change that faces the nearest skeleton
            turn = min(range(5), key=lambda k: abs(wrap(dy - TURNS[k])))
            phi = wrap(math.atan2(r, a) + TURNS[turn])
            ahead, lat = d * math.cos(phi), d * math.sin(phi)
            can_hit = charged and ahead > 0 and d < p["reach"] and abs(lat) < p["lat"]
            use = USE_MELEE if can_hit else (USE_SHIELD if d < p["far_shield"] else USE_NONE)
            if home == "corner" and not at_home and not (d < p["reach"] + 0.5):
                # transit: run (sprint) toward the corner the outward push leads to; face the way we run
                dyo = -math.atan2(pr, px)
                turn = min(range(5), key=lambda k: abs(wrap(dyo - TURNS[k])))
                act = [move_toward(px, pr, turn), 0, turn, USE_NONE]
            else:
                if home == "corner":
                    # at home (or a skeleton is in reach on the way): hold the corner, step out only for skeletons close to it
                    if d > p["near"] and d < p["chase"]: vx, vr = a, r
                    elif d < p["back"]: vx, vr = -a, -r
                    elif dist < p["home_r"] + 0.3: vx, vr = px, pr       # drift back into the corner
                    else: vx, vr = 0.0, 0.0
                elif s["hp"] < p["low_hp"]:
                    vx, vr = -a, -r                                         # back off from the nearest
                elif d > p["near"]:
                    vx, vr = a, r
                elif d < p["back"]:
                    vx, vr = -a, -r
                else:
                    vx, vr = 0.0, 0.0
                mv = move_toward(vx, vr, turn)
                if p.get("orbit") and mv in (0, 2):
                    # never stand still (skeletons aim where the bot is, not where it will be): circle the target, toward the side with
                    # fewer skeletons (lateral sum of the other close ones, after the turn); forward-diagonal keeps the sprint on
                    side = 0.0
                    for (a2, r2, d2, _) in zs[1:]:
                        if d2 < 8: side += math.sin(wrap(math.atan2(r2, a2) + TURNS[turn])) / max(1.0, d2)
                    right = side <= 0
                    mv = (5 if right else 6) if (p["orbit"] == "diag" and d > p["back"] + 0.6) else (3 if right else 4)
                if use == USE_SHIELD and not p["shield_walk"] and mv != 0 and d > p["near"] + 1.0:
                    use = USE_NONE                                          # sprint in instead of a slow shielded walk
                if home == "corner" and use == USE_NONE and p.get("shield_home", True):
                    use = USE_SHIELD
                act = [mv, 0, turn, use]
        self.since = 0 if act[3] == USE_MELEE else self.since + 1
        self.sh_up = self.sh_up + 1 if act[3] == USE_SHIELD else 0
        return act

    def act_kite(self, o):
        """k1 textbook kiting: 1) incoming arrow (closing, passes within threat_miss blocks within threat_t ticks) -> shield up and, if it is
        outside the front cone (|angle| > front rad), turn toward it; 2) otherwise face the nearest skeleton; full charge + in reach + under
        the crosshair -> hit; else shield up (walking with it up) while closing to `near`, stepping back inside `back`."""
        p, s = self.p, parse(o)
        zs, ars = s["zs"], s["ar"]
        charged = self.since >= p["cd"]
        threat = None
        for (la, lr, h, va, vr) in ars:
            v2 = va * va + vr * vr
            if v2 < 1e-4 or la * va + lr * vr >= 0: continue          # not closing
            tc = -(la * va + lr * vr) / v2                              # ticks to closest approach
            miss = math.hypot(la + va * tc, lr + vr * tc)
            if tc < p["threat_t"] and miss < p["threat_miss"] and (threat is None or tc < threat[0]): threat = (tc, la, lr)
        if zs:
            a, r, d, _ = zs[0]
            tf = min(range(5), key=lambda k: abs(wrap(-math.atan2(r, a) - TURNS[k])))
            phi = wrap(math.atan2(r, a) + TURNS[tf]); ahead, lat = d * math.cos(phi), d * math.sin(phi)
            can_hit = charged and ahead > 0 and d < p["reach"] and abs(lat) < p["lat"]
        else:
            a = r = 0.0; d = 99.0; tf = 2; can_hit = False
        turn = tf
        if can_hit and not (threat is not None and threat[0] < p.get("swing_safe", -1)):
            use = USE_MELEE
        else:
            use = USE_SHIELD if (threat is not None or d < p["shield_far"]) else USE_NONE
            if threat is not None and abs(math.atan2(threat[2], threat[1])) > p["front"]:
                turn = min(range(5), key=lambda k: abs(wrap(-math.atan2(threat[2], threat[1]) - TURNS[k])))
        px, pr = s["pos"]; dist = math.hypot(px, pr)
        if p.get("wall_r") and dist > p["wall_r"]: self.reached = True
        if p.get("wall_r") and not self.reached:
            # get the back to the wall first (fewer directions arrows can come from); shield up on the way, hit what is in reach
            vx, vr_ = (px, pr) if dist > 0.3 else (1.0, 0.0)
        elif not zs: vx, vr_ = 0.0, 0.0
        elif d > p["near"] and d < p.get("chase", 99): vx, vr_ = a, r
        elif d < p["back"]: vx, vr_ = -a, -r
        elif p.get("wall_r") and dist < p["wall_r"]: vx, vr_ = px, pr
        else: vx, vr_ = 0.0, 0.0
        act = [move_toward(vx, vr_, turn), 0, turn, use]
        self.phase = 3 if threat is not None else (4 if use == USE_MELEE else 5)
        self.since = 0 if act[3] == USE_MELEE else self.since + 1
        self.sh_up = self.sh_up + 1 if act[3] == USE_SHIELD else 0
        return act


    def act_phased(self, o):
        """v4: 1) escape: sprint straight out through the skeleton rings to the wall and slide into a corner (in the centre arrows come
        from every side; at the wall the skeletons mostly hit each other and kill each other off); 2) hold the corner with the shield up
        toward the nearest skeleton, hitting any that come within reach; 3) hunt: once few skeletons are left (they are hurt by the
        crossfire), chase the nearest and hit at full charge. Phase is a function of the obs (distance from centre, skeletons alive)
        plus the expert's memory of whether it already reached the wall."""
        p, s = self.p, parse(o)
        zs = s["zs"]
        px, pr = s["pos"]; dist = math.hypot(px, pr)
        charged = self.since >= p["cd"]
        if dist > p["wall_r"]: self.reached = True
        hunt = s["alive"] <= p["hunt_alive"] or (s["hp"] < p.get("hunt_hp_never", -1))
        if zs:
            a, r, d, _ = zs[0]
            dy = -math.atan2(r, a)
            tf = min(range(5), key=lambda k: abs(wrap(dy - TURNS[k])))      # turn that faces the nearest
            phi = wrap(math.atan2(r, a) + TURNS[tf]); ahead, lat = d * math.cos(phi), d * math.sin(phi)
            can_hit = charged and ahead > 0 and d < p["reach"] and abs(lat) < p["lat"]
        else:
            a = r = 0.0; d = 99.0; tf = 2; can_hit = False
        self.phase = 2 if hunt else (1 if self.reached else 0)
        if not hunt and not getattr(self, "reached", False):
            # escape: face and sprint outward (at the exact centre: straight ahead)
            if dist < 0.3: turn, mv = 2, 1
            else:
                dyo = -math.atan2(pr, px)
                turn = min(range(5), key=lambda k: abs(wrap(dyo - TURNS[k])))
                mv = move_toward(px, pr, turn)
            use = USE_NONE
            if p.get("escape_hit") and zs:   # hit something right in the way if the charge is full (no turn change)
                ph2 = wrap(math.atan2(r, a) + TURNS[turn]); ah2, la2 = d * math.cos(ph2), d * math.sin(ph2)
                if charged and ah2 > 0 and d < p["reach"] and abs(la2) < p["lat"]: use = USE_MELEE
            act = [mv, 1 if p.get("escape_jump") else 0, turn, use]
        elif not hunt:
            # hold the corner: face the nearest, shield up, hit what is in reach, step out a little for close ones, slide back
            turn = tf
            jump = 0
            if p.get("crit") and can_hit:
                # critical hit (x1.5): jump with the shield up, strike while falling and low enough that the level crosshair still
                # meets the skeleton (eye height + bot height above ground < skeleton height); fall back to a plain hit if it fails
                h, vy, ground = o[1] * 8, o[4], o[5] > 0.5
                if not ground and vy < 0 and h < p["crit_h"]: use = USE_MELEE
                elif ground and self.jump_t > p["crit_wait"]: use = USE_MELEE
                elif ground: use, jump = USE_SHIELD, 1
                else: use = USE_SHIELD
            elif can_hit: use = USE_MELEE
            else: use = USE_SHIELD
            if p.get("crit") and not can_hit and o[5] > 0.5: self.jump_t = -1   # target lost: the next crit try starts fresh
            if zs and d < p["hold_chase"] and d > p["near"]: vx, vr = a, r
            elif zs and d < p["back"]: vx, vr = -a, -r
            elif dist < p["corner_r"]: vx, vr = px, pr
            else: vx, vr = 0.0, 0.0
            mv = move_toward(vx, vr, turn)
            act = [mv, jump, turn, use]
        else:
            # hunt (v1 behaviour)
            turn = tf
            use = USE_MELEE if can_hit else (USE_SHIELD if d < p["far_shield"] else USE_NONE)
            if not zs: vx, vr = 0.0, 0.0
            elif d > p["near"]: vx, vr = a, r
            elif d < p["back"]: vx, vr = -a, -r
            else: vx, vr = 0.0, 0.0
            mv = move_toward(vx, vr, turn)
            if use == USE_SHIELD and mv != 0 and d > p["near"] + 1.0: use = USE_NONE
            act = [mv, 0, turn, use]
        self.since = 0 if act[3] == USE_MELEE else self.since + 1
        self.sh_up = self.sh_up + 1 if act[3] == USE_SHIELD else 0
        self.jump_t = 0 if (act[3] == USE_MELEE or self.jump_t < 0) else (self.jump_t + 1 if (act[1] or self.jump_t > 0) else 0)   # steps since the crit jump started
        return act


def flat(act, sizes=(7, 2, 5, 3)):
    mv, jp, tn, us = act
    return ((mv * sizes[1] + jp) * sizes[2] + tn) * sizes[3] + us


def rew_skel(ev):
    own, _, arrows, _, lost, died, _, _, _, _ = ev[:10]
    return (0 if died else SURV_SKEL) - 0.1 * arrows + own - (5 if died else 0)


def rew_skel2(ev):
    own, _, arrows, _, lost, died, cleared, _, _, _ = ev[:10]
    return (0 if died else 0.001) - 1.0 * arrows - (10 if died else 0) + own + (10 if cleared else 0)


EV_COLS = ["own_kills", "all_kills", "arrow_hits", "self_hurt_events", "hp_lost", "died", "cleared", "sword_hits", "t", "hp", "blocked"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="v1", help="comma list; arenas are dealt round-robin to the variants")
    ap.add_argument("--envs", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--games", type=int, default=0, help="eval: games per variant; each arena plays a fixed number of games (no early-finish bias)")
    ap.add_argument("--minutes", type=float, default=0, help="record: wall-clock budget; episodes still running at the end are dropped")
    ap.add_argument("--record", default="", help="directory for .npz shards (record mode)")
    ap.add_argument("--shard_eps", type=int, default=50)
    ap.add_argument("--out", default="", help="eval output dir (episodes.csv, summary.json)")
    ap.add_argument("--speed", type=float, default=1)
    ap.add_argument("--rew", default="skel")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--spawn_fix", action="store_true", help="Z_SPAWN_FIX=1: all 100 skeletons really spawn at step 1 (see skel_env.js)")
    ap.add_argument("--charge_obs", action="store_true", help="Z_CHARGE_OBS=1: obs + sword charge (98 dims, as the kite runs)")
    ap.add_argument("--extra", default="{}", help="variant parameter overrides, JSON {variant: {k: v}}")
    a = ap.parse_args()
    names = a.variants.split(",")
    extra = json.loads(a.extra)
    params = {n: dict(VARIANTS[n.split("+")[0]], **extra.get(n, {})) for n in names}
    E = a.envs
    arena_var = [names[i % len(names)] for i in range(E)]
    per_arena = math.ceil(a.games / (E / len(names))) if a.games else 0
    experts = [Expert(arena_var[i], params[arena_var[i]]) for i in range(E)]
    env = Mcskel(n_env=E, speed=a.speed, kit="sword", rew=a.rew, steps=a.steps, workers=a.workers,
                 servers=[[25565, 25575], [25566, 25576]], extra_env={"Z_EVLOG": "1", **({"Z_SPAWN_FIX": "1"} if a.spawn_fix else {}), **({"Z_CHARGE_OBS": "1"} if a.charge_obs else {})})
    OBS = env.OBS; assert OBS == OBS_DIM + (1 if a.charge_obs else 0), OBS
    outd = Path(a.out or a.record); outd.mkdir(parents=True, exist_ok=True)
    (outd / "params.json").write_text(json.dumps({"variants": params, "args": vars(a)}, indent=1))
    epf = open(outd / "episodes.csv", "a", newline=""); epw = csv.writer(epf)
    if epf.tell() == 0:
        epw.writerow(["variant", "arena", "ep_in_arena", "steps", "seconds", "own_kills", "all_kills", "arrow_hits", "hp_lost", "died", "cleared", "sword_hits", "melee_presses", "shield_steps", "blocked", "rew_skel", "rew_skel2", "env_rew"])
    # per-arena buffers for the running episode
    def fresh(): return {k: [] for k in ("obs", "act", "ev", "env_rew", "phase")}
    buf = [fresh() for _ in range(E)]
    ep_count = [0] * E
    shard, shard_n, ep_id = [], 0, 0
    mismatch, max_mis = 0, 0.0
    t0 = time.time(); o = env.observe().reshape(E, OBS); step = 0

    def flush_shard(final=False):
        nonlocal shard, shard_n
        if not shard or not a.record: return
        cat = lambda k, dt: np.concatenate([e[k] for e in shard]).astype(dt)
        np.savez_compressed(outd / f"shard_{shard_n:03d}.npz", obs=cat("obs", np.float32), act_move=cat("act", np.int8)[:, 0], act_jump=cat("act", np.int8)[:, 1],
                            act_turn=cat("act", np.int8)[:, 2], act_use=cat("act", np.int8)[:, 3], charge=cat("charge", np.float32), expert_phase=cat("phase", np.int8),
                            rewards_skel=cat("rs", np.float32), rewards_skel2=cat("rs2", np.float32), env_reward=cat("env_rew", np.float32),
                            events=cat("ev", np.float32), event_cols=np.array(EV_COLS), done=cat("done", bool), episode_id=cat("eid", np.int32),
                            step_in_episode=cat("tix", np.int32), variant=np.concatenate([np.full(len(e["obs"]), e["variant"]) for e in shard]))
        print(f"shard {shard_n}: {len(shard)} episodes, {sum(len(e['obs']) for e in shard)} steps", flush=True)
        shard, shard_n = [], shard_n + 1

    while True:
        acts = [experts[i].act(o[i]) for i in range(E)]
        phases = [experts[i].phase for i in range(E)]
        r, d, v, _ = env.step(np.array([flat(x) for x in acts]).reshape(E, 1))
        evs = env.last_ev
        step += 1
        for i in range(E):
            if v[i, 0] <= 0:
                experts[i].reset(); continue
            ev = evs[i]
            B = buf[i]
            B["obs"].append(o[i].copy()); B["act"].append(acts[i]); B["ev"].append(ev); B["env_rew"].append(float(r[i, 0])); B["phase"].append(phases[i])
            if d[i, 0]:
                evm = np.array(B["ev"], np.float32)
                rs = np.array([rew_skel(e) for e in B["ev"]], np.float32); rs2 = np.array([rew_skel2(e) for e in B["ev"]], np.float32)
                envr = np.array(B["env_rew"], np.float32)
                ref = rs if a.rew == "skel" else rs2 if a.rew == "skel2" else None
                if ref is not None:
                    mm = float(np.abs(ref - envr).max()); max_mis = max(max_mis, mm); mismatch += int(mm > 1e-4)
                acts_a = np.array(B["act"], np.int8)
                # charge before each step's action = env formula from steps since the previous melee press
                ch, since = [], 99
                for x in acts_a:
                    ch.append(min(1.0, (since * 2 + 0.5) / 12.5)); since = 0 if x[3] == USE_MELEE else since + 1
                n = len(rs)
                row = [arena_var[i], i, ep_count[i], n, n / 10, int(evm[:, 0].sum()), int(evm[:, 1].sum()), int(evm[:, 2].sum()), round(float(evm[:, 4].sum()), 2),
                       int(evm[-1, 5]), int(evm[-1, 6]), int(evm[:, 7].sum()), int((acts_a[:, 3] == USE_MELEE).sum()), int((acts_a[:, 3] == USE_SHIELD).sum()), int(evm[:, 10].sum()) if evm.shape[1] > 10 else -1,
                       round(float(rs.sum()), 3), round(float(rs2.sum()), 3), round(float(envr.sum()), 3)]
                counted = (not a.games) or ep_count[i] < per_arena
                if counted:
                    epw.writerow(row); epf.flush()
                    if a.record:
                        dn = np.zeros(n, bool); dn[-1] = True
                        shard.append(dict(obs=np.array(B["obs"], np.float32), act=acts_a, phase=np.array(B["phase"], np.int8), charge=np.array(ch, np.float32), rs=rs, rs2=rs2, env_rew=envr, ev=evm, done=dn,
                                          eid=np.full(n, ep_id, np.int32), tix=np.arange(n, dtype=np.int32), variant=arena_var[i]))
                        ep_id += 1
                        if len(shard) >= a.shard_eps: flush_shard()
                ep_count[i] += 1
                buf[i] = fresh(); experts[i].reset()
        o = env.observe().reshape(E, OBS)
        if step % 600 == 0:
            print(f"step {step} {time.time()-t0:.0f}s sync {env.sync:.2f} episodes {sum(ep_count)} min/arena {min(ep_count)} reward-mismatch eps {mismatch} max {max_mis:.2e}", flush=True)
        if a.games and min(ep_count) >= per_arena: break
        if a.minutes and time.time() - t0 > a.minutes * 60: break
    flush_shard(final=True)
    print(f"done {time.time()-t0:.0f}s, reward-mismatch episodes {mismatch} (max abs diff {max_mis:.2e})", flush=True)
    env.close()


if __name__ == "__main__":
    main()
