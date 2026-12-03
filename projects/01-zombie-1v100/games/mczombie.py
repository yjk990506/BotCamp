"""1 AI vs 100 ZOMBIES in Minecraft, through ../zombie_env.js (local server must be running).
One bot per arena with iron sword, iron axe, bow + 32 arrows, shield, 24 cobblestone, iron helmet and chestplate. Zombies
come in growing waves (3, 5, 7, ...) up to `total`; the episode ends at death, when all are killed, or after `steps` steps.
Reward: +1 per zombie killed, +0.15 per zombie hurt (v2), -0.5 x damage taken / 20, -3 on death, +3 for clearing all.
Action = move (7) x jump (2) x turn (5) x use (7) = 490; use: none, melee, hold sword, hold axe, bow (v2: one press = full draw, auto release), place block below, shield.
"""
import atexit, json, os, subprocess
import numpy as np

MC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder: zombie_env.js and node_modules live here
N_MOVE, N_JUMP, N_TURN, N_USE = 7, 2, 5, 7
USES = ["none", "melee", "sword", "axe", "bow", "block", "shield"]


# basic kit (v5): sword + shield only, so the agent chooses among none / melee / shield (indices into USES)
BASIC_USES = [0, 1, 6]


def decode(a, n_use=N_USE, use_map=None):
    a = int(a)
    use = a % n_use; a //= n_use
    if use_map: use = use_map[use]
    turn = a % N_TURN; a //= N_TURN
    jump = a % N_JUMP; a //= N_JUMP
    return [a, jump, turn, use]


class Mczombie:
    N_ACTIONS = N_MOVE * N_JUMP * N_TURN * N_USE

    def __init__(self, n_env=8, seed=0, speed=5, total=100, steps=1200, wave=100, extra_env=None, workers=1, kit="full", rew="v3", timepen=0.0):
        # kit "basic" = iron sword + shield, natural regeneration (v5); rew = "survive" / "fight" / "v3" (see zombie_env.js)
        self.use_map = BASIC_USES if kit == "basic" else None
        self.n_use = len(self.use_map) if self.use_map else N_USE
        self.N_ACTIONS = N_MOVE * N_JUMP * N_TURN * self.n_use
        self.ep_log = []   # per finished episode: kills, steps, died, cleared, hits
        extra_env = dict(extra_env or {}, Z_KIT=kit, Z_REW=rew, Z_TIMEPEN=str(timepen))
        # workers > 1: split the arenas over several Node processes (one Node process drives ~8 bots at most; 2026-12-02 benchmark)
        self.E, self.N = n_env, 1
        base = dict(os.environ, MC_SPEED=str(speed), Z_TOTAL=str(total), Z_STEPS=str(steps), Z_WAVE=str(wave), **(extra_env or {}))
        sizes = [n_env // workers + (1 if w < n_env % workers else 0) for w in range(workers)]
        self.ps, self.sizes, off = [], sizes, 0
        for w, k in enumerate(sizes):
            env = dict(base, Z_ARENA0=str(off))
            if workers > 1: env["Z_PREFIX"] = f"{base.get('Z_PREFIX', 'za')}{w}_"
            self.ps.append(subprocess.Popen(["node", "zombie_env.js"], cwd=MC, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, bufsize=1))
            off += k
        rs = self._call_all([{"cmd": "init", "k": k} for k in sizes])
        self.OBS = rs[0]["OBS"]
        self._obs = np.array(sum((r["obs"] for r in rs), []), np.float32).reshape(self.E, 1, self.OBS)
        self.stats = self._zero_stats()
        self.last_rec = None
        atexit.register(self.close)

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
        return {"agent_steps": 0, "episodes": 0, "hits": 0, "kills": 0, "deaths": 0, "clears": 0, "len": 0, "shots": 0, "blocks": 0, "maxY": 0.0,
                **{f"use_{u}": 0 for u in USES}}

    def observe(self):
        return self._obs

    def step(self, action):
        acts = [decode(a, self.n_use, self.use_map) for a in np.asarray(action).reshape(-1)]
        msgs, i = [], 0
        for k in self.sizes:
            msgs.append({"cmd": "step", "a": acts[i:i + k]}); i += k
        rs = self._call_all(msgs)
        cat = lambda key: sum((r[key] for r in rs), [])
        self._obs = np.array(cat("obs"), np.float32).reshape(self.E, 1, self.OBS)
        self.last_rec = cat("rec") if rs[0].get("rec") is not None else None
        rew = np.array(cat("rew"), np.float32).reshape(self.E, 1)
        done = np.array(cat("done"), bool).reshape(self.E, 1)
        valid = np.array(cat("valid"), np.float32).reshape(self.E, 1)
        for r in rs:
            info = r["info"]
            self.ep_log += info.get("eps", [])
            for k in ("episodes", "hits", "kills", "deaths", "clears", "len", "shots", "blocks"):
                self.stats[k] += info[k]
            self.stats["maxY"] = max(self.stats["maxY"], info["maxY"])
            for k, u in enumerate(USES):
                self.stats[f"use_{u}"] += info["uses"][k]
        self.stats["agent_steps"] += int(valid.sum())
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
    return {"episodes": s["episodes"], "hits_per_ep": s["hits"] / e, "kills_per_ep": s["kills"] / e, "death_frac": s["deaths"] / e, "clear_frac": s["clears"] / e,
            "ep_s": s["len"] / e / 10, "shots_per_ep": s["shots"] / e, "blocks_per_ep": s["blocks"] / e, "maxY": s["maxY"],
            **{f"u_{u}": s[f"use_{u}"] / used for u in USES[1:]}}
