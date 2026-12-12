"""Python side of the game: starts duel_env.js (the rules are at the top of that file) and passes actions and observations.
One action per bot = move (7) x jump (2) x turn (5) x use (9) = 630. Arrays are (rooms, 2, ...): slot 0 = Red, slot 1 = Blue.
sim=True runs the copy (no Minecraft server); sim=False joins a local server (port, rcon)."""
import atexit, json, os, subprocess
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_MOVE, N_JUMP, N_TURN, N_USE = 7, 2, 5, 9
USES = ["none", "under", "front_lo", "front_hi", "above", "punch", "dig_front", "dig_down", "fill_front"]
EP_COLS = ["steps", "winner", "red_cause", "blue_cause", "room", "red_delay", "dangers_removed", "dangers", "blocks", "punches", "max_height"]


def decode(a):
    a = int(a)
    use = a % N_USE; a //= N_USE
    turn = a % N_TURN; a //= N_TURN
    jump = a % N_JUMP; a //= N_JUMP
    return [a, jump, turn, use]


class Duel:
    N, N_ACTIONS = 2, N_MOVE * N_JUMP * N_TURN * N_USE

    def __init__(self, n_env=4, sim=True, procs=1, speed=1, port=25565, rcon=25575, extra_env=None):
        # procs > 1: the rooms are split over that many node processes (one CPU core each)
        self.E = n_env
        self.ep_log = []   # one row per finished game (EP_COLS)
        env = dict(os.environ, MC_SPEED=str(speed), MC_PORT=str(port), RCON_PORT=str(rcon), **({"SIM": "1"} if sim else {})); env.update(extra_env or {})
        procs = max(1, min(procs, n_env)); self.ks = [n_env // procs + (1 if q < n_env % procs else 0) for q in range(procs)]
        a0 = int(env.get("ARENA0", "0")); offs = [a0 + sum(self.ks[:q]) for q in range(len(self.ks))]   # each process gets its own rooms
        self.ps = [subprocess.Popen(["node", "duel_env.js"], cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=dict(env, ARENA0=str(o)), bufsize=1) for o in offs]
        rs = self._call([{"cmd": "init", "k": k} for k in self.ks])
        self.OBS = rs[0]["OBS"]
        self._obs = np.array([o for r in rs for o in r["obs"]], np.float32).reshape(self.E, self.N, self.OBS)
        self.stats = self.zero_stats(); self.last_rec = None
        atexit.register(self.close)

    def _call(self, ms):   # one message per process: send all, then read all (the processes work at the same time)
        for p, m in zip(self.ps, ms):
            p.stdin.write(json.dumps(m) + "\n"); p.stdin.flush()
        rs = [json.loads(p.stdout.readline()) for p in self.ps]
        for r in rs:
            if "error" in r:
                raise RuntimeError(r["error"])
        return rs

    def zero_stats(self):
        return {"agent_steps": 0, "episodes": 0, "red_wins": 0, "len": 0, "blocks": 0, "maxH": 0.0, "hits": 0, **{f"use_{u}": 0 for u in USES}}

    def observe(self):
        return self._obs

    def step(self, action):
        acts = [decode(a) for a in np.asarray(action).reshape(-1)]; ms, at = [], 0
        for k in self.ks:
            ms.append({"cmd": "step", "a": acts[at:at + k * self.N]}); at += k * self.N
        rs = self._call(ms); cat = lambda key: [x for r in rs for x in r[key]]
        self._obs = np.array(cat("obs"), np.float32).reshape(self.E, self.N, self.OBS)
        self.last_rec = cat("rec") if rs[0].get("rec") is not None else None
        rew = np.array(cat("rew"), np.float32).reshape(self.E, self.N)
        done = np.array(cat("done"), bool).reshape(self.E, self.N)
        valid = np.array(cat("valid"), np.float32).reshape(self.E, self.N)   # 0 = no decision this step (dead bot, or the room is being reset)
        for r in rs:
            info = r["info"]; self.ep_log += info["eps"]
            for k in ("episodes", "red_wins", "len", "blocks", "maxH", "hits"):
                self.stats[k] += info[k]
            for k, u in enumerate(USES):
                self.stats[f"use_{u}"] += info["uses"][k]
        self.stats["agent_steps"] += int(valid.sum())
        return rew, done, valid

    def close(self):
        for p in self.ps:
            if p.poll() is None:
                try:
                    p.stdin.close(); p.wait(timeout=10)
                except Exception:
                    p.kill()


def summary(s):
    e = max(1, s["episodes"]); used = max(1, sum(s[f"use_{u}"] for u in USES))
    return {"episodes": s["episodes"], "red_win_frac": s["red_wins"] / e, "punches_per_game": s["hits"] / e, "game_s": s["len"] / e / 10, "blocks_per_game": s["blocks"] / e,
            "max_height": s["maxH"] / e, **{f"u_{u}": s[f"use_{u}"] / used for u in USES[1:]}}
