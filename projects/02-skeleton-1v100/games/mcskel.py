"""1 AI vs 100 skeletons, through ../skel_env.js (a local server must be running).
Copied from the project 01 zombie wrapper, so the zombie kits and rewards still work here.
Kits: "sword" (used for the video) = none / melee / shield, "shield" = none / shield, "basic" and "full" = the zombie kits.
Action = move (7) x jump (2) x turn (5) x use (one of the kit's uses). The reward is computed in skel_env.js (`rew`, see Z_REW there).
"""
import atexit, collections, json, os, subprocess
import numpy as np

MC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder: skel_env.js and node_modules live here
N_MOVE, N_JUMP, N_TURN, N_USE = 7, 2, 5, 7
USES = ["none", "melee", "sword", "axe", "bow", "block", "shield"]


# basic kit: sword + shield only, so the agent chooses among none / melee / shield (indices into USES)
BASIC_USES = [0, 1, 6]
KIT_USES = {"shield": [0, 6], "sword": [0, 1, 6], "basic": BASIC_USES}


def decode(a, n_use=N_USE, use_map=None):
    a = int(a)
    use = a % n_use; a //= n_use
    if use_map: use = use_map[use]
    turn = a % N_TURN; a //= N_TURN
    jump = a % N_JUMP; a //= N_JUMP
    return [a, jump, turn, use]


class Mcskel:
    N_ACTIONS = N_MOVE * N_JUMP * N_TURN * N_USE

    N_LEVELS = 9   # skel_env.js LEVELS (Z_CURR=1): 0-3 one skeleton in front (health 2, 6, 10, 20), 4 one skeleton 5-7 blocks away, 5/6/7 = 3/10/30, 8 = the real game (100)

    def __init__(self, n_env=8, seed=0, speed=1, total=100, steps=1200, wave=100000, extra_env=None, workers=1, kit="shield", rew="survive", timepen=0.0, servers=None,
                 curriculum=False, curr_real=2, curr_window=60, curr_pass=0.6, curr_old=0.2, curr_start=0):
        # curriculum (start-state curriculum, after Florensa et al. 2017 and Salimans & Chen 2018): each arena starts its next episode at a
        # level chosen here. The first curr_real arenas always play the real game (the last level). The others play the frontier level, or with
        # probability curr_old a level already passed (so it is not forgotten). The frontier moves up one level when the clear rate of its
        # last curr_window episodes reaches curr_pass. The last level is never "passed": the frontier stops there.
        self.curr = bool(curriculum); self.curr_real, self.curr_window, self.curr_pass, self.curr_old = curr_real, curr_window, curr_pass, curr_old
        self.frontier = curr_start; self.hist = [collections.deque(maxlen=curr_window) for _ in range(self.N_LEVELS)]
        self.rng = np.random.default_rng(seed + 7)
        if self.curr: extra_env = dict(extra_env or {}, Z_CURR="1")
        # servers: [[mc_port, rcon_port], ...]: worker w uses server w % len(servers); arena slots restart at 0 on each server
        # rew: "skel2" for the video; the other modes are listed in skel_env.js
        self.use_map = KIT_USES.get(kit)
        self.n_use = len(self.use_map) if self.use_map else N_USE
        self.N_ACTIONS = N_MOVE * N_JUMP * N_TURN * self.n_use
        self.ep_log = []   # per finished episode: skeletons dead, steps, died, cleared, skeleton hurt, own kills, level, blocks, combos, full hits
        extra_env = dict(extra_env or {}, Z_KIT=kit, Z_REW=rew, Z_TIMEPEN=str(timepen))
        # workers > 1: split the arenas over several Node processes (one Node process keeps up with about 8 bots)
        self.E, self.N = n_env, 1
        base = dict(os.environ, MC_SPEED=str(speed), Z_TOTAL=str(total), Z_STEPS=str(steps), Z_WAVE=str(wave), **(extra_env or {}))
        sizes = [n_env // workers + (1 if w < n_env % workers else 0) for w in range(workers)]
        self.ps, self.sizes, off = [], sizes, 0
        for w, k in enumerate(sizes):
            env = dict(base, Z_ARENA0=str(off))
            if servers:
                sv = servers[w % len(servers)]
                env.update(MC_PORT=str(sv[0]), RCON_PORT=str(sv[1]), Z_ARENA0=str(sum(sizes[q] for q in range(w) if q % len(servers) == w % len(servers))))
            if workers > 1: env["Z_PREFIX"] = f"{base.get('Z_PREFIX', 'sk')}{w}_"
            self.ps.append(subprocess.Popen(["node", "skel_env.js"], cwd=MC, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, bufsize=1))
            off += k
        self.next_lv = [self._pick(i) for i in range(n_env)] if self.curr else None
        rs = self._call_all([dict({"cmd": "init", "k": k}, **({"lv": self.next_lv[sum(sizes[:w]):sum(sizes[:w]) + k]} if self.curr else {})) for w, k in enumerate(sizes)])
        self.OBS = rs[0]["OBS"]
        self._obs = np.array(sum((r["obs"] for r in rs), []), np.float32).reshape(self.E, 1, self.OBS)
        self.stats = self._zero_stats()
        self.last_rec = None
        self.last_ev = None
        self.sync = 1.0
        atexit.register(self.close)

    def _pick(self, i):
        if i < self.curr_real: return self.N_LEVELS - 1
        if self.frontier > 0 and self.rng.random() < self.curr_old: return int(self.rng.integers(0, self.frontier))
        return self.frontier

    def _curr_update(self, ep):   # ep = info.eps row: [kills, t, died, cleared, hits, botKills, level, blocked]
        lv = int(ep[6]) if len(ep) > 6 else -1
        if lv < 0: return
        self.hist[lv].append(int(ep[3])); self.stats[f"ep_L{lv}"] += 1; self.stats[f"clr_L{lv}"] += int(ep[3])
        h = self.hist[self.frontier]
        if self.frontier < self.N_LEVELS - 1 and len(h) >= self.curr_window and np.mean(h) >= self.curr_pass:
            self.frontier += 1

    def _call_all(self, msgs):
        for p, m in zip(self.ps, msgs):
            p.stdin.write(json.dumps(m) + "\n"); p.stdin.flush()
        out = []
        for p in self.ps:
            r = json.loads(p.stdout.readline())
            if "error" in r:
                raise RuntimeError(r["error"])
            out.append(r)
        return out

    def _zero_stats(self):
        return {**{f"ep_L{k}": 0 for k in range(self.N_LEVELS)}, **{f"clr_L{k}": 0 for k in range(self.N_LEVELS)}, "frontier": 0, "blocked": 0,
                "botkills": 0, "swordhits": 0, "agent_steps": 0, "episodes": 0, "hits": 0, "kills": 0, "deaths": 0, "clears": 0, "len": 0, "shots": 0, "blocks": 0, "maxY": 0.0,
                **{f"use_{u}": 0 for u in USES}}

    def observe(self):
        return self._obs

    def step(self, action):
        acts = [decode(a, self.n_use, self.use_map) for a in np.asarray(action).reshape(-1)]
        msgs, i = [], 0
        for k in self.sizes:
            msgs.append(dict({"cmd": "step", "a": acts[i:i + k]}, **({"lv": self.next_lv[i:i + k]} if self.curr else {}))); i += k
        rs = self._call_all(msgs)
        self.sync = min(r["info"].get("sync", 1) for r in rs)   # for train_rmappo.py (server keeping real time: 1)
        cat = lambda key: sum((r[key] for r in rs), [])
        self._obs = np.array(cat("obs"), np.float32).reshape(self.E, 1, self.OBS)
        self.last_rec = cat("rec") if rs[0].get("rec") is not None else None
        self.last_ev = cat("evlog") if rs[0].get("evlog") is not None else None   # Z_EVLOG=1 only: per-arena raw events, None while resetting
        rew = np.array(cat("rew"), np.float32).reshape(self.E, 1)
        done = np.array(cat("done"), bool).reshape(self.E, 1)
        valid = np.array(cat("valid"), np.float32).reshape(self.E, 1)
        if self.curr:   # an arena that ended this step has already reset with next_lv; choose the level for its following episode
            for a_ in np.flatnonzero(done.reshape(-1)): self.next_lv[a_] = self._pick(int(a_))
        for r in rs:
            info = r["info"]
            self.ep_log += info.get("eps", [])
            if self.curr:
                for ep in info.get("eps", []): self._curr_update(ep)
            self.stats["blocked"] += info.get("blocked", 0)
            self.stats["combos"] = self.stats.get("combos", 0) + sum(ep[8] for ep in info.get("eps", []) if len(ep) > 8)
            self.stats["fullhits"] = self.stats.get("fullhits", 0) + sum(ep[9] for ep in info.get("eps", []) if len(ep) > 9)
            for k in ("episodes", "hits", "kills", "deaths", "clears", "len", "shots", "blocks"):
                self.stats[k] += info[k]
            self.stats["botkills"] += info.get("botkills", 0); self.stats["swordhits"] += info.get("swordhits", 0)
            self.stats["maxY"] = max(self.stats["maxY"], info["maxY"])
            for k, u in enumerate(USES):
                self.stats[f"use_{u}"] += info["uses"][k]
        self.stats["agent_steps"] += int(valid.sum()); self.stats["frontier"] = self.frontier
        return rew, done, valid, {}

    def close(self):
        for p in self.ps:
            if p.poll() is None:
                try:
                    p.stdin.close(); p.wait(timeout=10)
                except Exception:
                    p.kill()


def summary(s, n=1):
    e = max(1, s["episodes"]); used = max(1, sum(s[f"use_{u}"] for u in USES))
    return {"episodes": s["episodes"], "hits_per_ep": s["hits"] / e, "kills_per_ep": s["kills"] / e, "botkills_per_ep": s["botkills"] / e, "swordhits_per_ep": s["swordhits"] / e, "death_frac": s["deaths"] / e, "clear_frac": s["clears"] / e,
            "ep_s": s["len"] / e / 10, "blocks_ep": s.get("blocked", 0) / e, "combos_ep": s.get("combos", 0) / e, "fullhits_ep": s.get("fullhits", 0) / e, "frontier": s.get("frontier", 0),
            **{f"ep_L{k}": s.get(f"ep_L{k}", 0) for k in range(Mcskel.N_LEVELS)}, **{f"clr_L{k}": s.get(f"clr_L{k}", 0) for k in range(Mcskel.N_LEVELS)}, "shots_per_ep": s["shots"] / e, "blocks_per_ep": s["blocks"] / e, "maxY": s["maxY"],
            **{f"u_{u}": s[f"use_{u}"] / used for u in USES[1:]}}
