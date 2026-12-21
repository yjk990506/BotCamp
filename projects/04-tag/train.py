"""Tag 1 vs 1: PPO trainer for tag_env.js (the copy of the game without a Minecraft server).

Two networks with fixed roles: network 0 is always the Chaser (tagger, seat 0), network 1 always the Evader (runner, seat 1). Each is a GRU actor
on the bot's own observation plus a critic on [own observation, whole-game state] (training only). Reward: winner +1, loser -1, and with --surv a
small amount per 0.1 s step to the runner while the game runs (the same amount off the tagger).
--alt N: train one role for N iterations against frozen recent snapshots of the other, then swap. Without --alt both learn at once, with a share of
games against frozen past checkpoints (--pool).
Fixed-opponent tests every --eval_every iterations (never used for learning): each network against the hand-written bot of the other role,
and the tagger's win share in network-vs-network games.

Usage: python train.py --out runs/<name> --iters 2000 [game settings, see README]
Writes <out>/log.csv, eval.csv, ckpt/itNNNN.pt
"""
import argparse, copy, csv, json, os, subprocess, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MC = os.path.dirname(os.path.abspath(__file__))   # folder with tag_env.js
HID = 256


class Env:
    def __init__(self, n_env, procs, seed, cfg):
        procs = max(1, min(procs, n_env)); self.E = n_env; self.cfg = cfg; self.seed = seed
        self.ks = [n_env // procs + (1 if q < n_env % procs else 0) for q in range(procs)]; self.off = np.cumsum([0] + self.ks)
        self.ps = [subprocess.Popen(["node", "tag_env.js"], cwd=MC, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) for _ in self.ks]
        self.reset()

    def _call(self, ms):
        for p, m in zip(self.ps, ms): p.stdin.write(json.dumps(m) + "\n"); p.stdin.flush()
        rs = [json.loads(p.stdout.readline()) for p in self.ps]
        for r in rs:
            if "error" in r: raise RuntimeError(r["error"])
        return rs

    def _take(self, rs):
        cat = lambda k: [x for r in rs for x in r[k]]
        self.obs = torch.tensor(cat("obs"), dtype=torch.float32).view(self.E, 2, self.OBS)
        self.gs = torch.tensor(cat("gs"), dtype=torch.float32).view(self.E, self.GDIM)
        return cat

    def reset(self, cfg=None):
        self.seed += 1000
        rs = self._call([{"cmd": "init", "k": k, "seed": self.seed + q, "cfg": cfg or self.cfg} for q, k in enumerate(self.ks)])
        self.OBS, self.GDIM, self.NVEC = rs[0]["OBS"], rs[0]["GDIM"], rs[0]["NVEC"]; self._take(rs)

    def step(self, act):
        a = act.view(-1, len(self.NVEC)).tolist()
        rs = self._call([{"cmd": "step", "a": a[self.off[q] * 2:self.off[q + 1] * 2]} for q in range(len(self.ks))]); cat = self._take(rs)
        rew = torch.tensor(cat("rew"), dtype=torch.float32).view(self.E, 2)
        gdone = torch.tensor(cat("gdone"), dtype=torch.bool)
        eps = [dict(e, e=e["e"] + int(self.off[q])) for q, r in enumerate(rs) for e in r["eps"]]
        return rew, gdone, eps

    def close(self):
        for p in self.ps:
            try: p.stdin.close(); p.wait(timeout=5)
            except Exception: p.kill()


class Net(nn.Module):
    def __init__(self, obs, gdim, nvec):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(obs, HID), nn.Tanh()); self.gru = nn.GRUCell(HID, HID)
        self.heads = nn.ModuleList([nn.Linear(HID, n) for n in nvec])
        self.critic = nn.Sequential(nn.Linear(obs + gdim, HID), nn.Tanh(), nn.Linear(HID, HID), nn.Tanh(), nn.Linear(HID, 1))

    def act(self, x, h):
        h = self.gru(self.enc(x), h); return [hd(h) for hd in self.heads], h

    def value(self, x, g):
        return self.critic(torch.cat([x, g], -1)).squeeze(-1)


def sample(logits, greedy=False):
    acts, lp = [], 0
    for lo in logits:
        d = torch.distributions.Categorical(logits=lo); a = lo.argmax(-1) if greedy else d.sample(); acts.append(a); lp = lp + d.log_prob(a)
    return torch.stack(acts, -1), lp


def play(env, tagger, runner, games, cfg):
    """Fixed-opponent test. tagger / runner: a network, or None = the env's hand-written bot (cfg must set script accordingly).
    Returns the tagger's win share and the games."""
    env.reset(cfg); E = env.E; quota = -(-games // E); cnt = np.zeros(E, int); eps = []; h = torch.zeros(E, 2, HID)
    with torch.no_grad():
        while cnt.min() < quota:
            act = torch.zeros(E, 2, len(env.NVEC), dtype=torch.long)
            for s, net in enumerate((tagger, runner)):
                if net is not None:
                    lo, h2 = net.act(env.obs[:, s], h[:, s]); act[:, s] = sample(lo)[0]; h[:, s] = h2
            _, gdone, ep = env.step(act); h[gdone] = 0
            for e in ep:
                if cnt[e["e"]] < quota: cnt[e["e"]] += 1; eps.append(e)
    return float(np.mean([e["tag"] for e in eps])), eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--envs", type=int, default=128); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--T", type=int, default=128); ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--gamma", type=float, default=0.995); ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=0.01); ap.add_argument("--clip", type=float, default=0.2); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--mbs", type=int, default=4)
    ap.add_argument("--pool", type=float, default=0.2, help="share of games where one side is a frozen past checkpoint of its role"); ap.add_argument("--snap", type=int, default=10)
    ap.add_argument("--script_share", type=float, default=0.0, help="share of games where one side is the hand-written bot (an opponent only)")
    ap.add_argument("--half", type=int, default=9); ap.add_argument("--walls", default="11,14"); ap.add_argument("--pillars", default="6,8"); ap.add_argument("--boxes", default="0,0"); ap.add_argument("--box", default="2,3"); ap.add_argument("--Tgame", type=float, default=300); ap.add_argument("--freeze", type=float, default=0)
    ap.add_argument("--dist", default="10,16"); ap.add_argument("--wool", type=int, default=16); ap.add_argument("--dig", type=float, default=1.2); ap.add_argument("--surv", type=float, default=0.0); ap.add_argument("--full", type=int, default=0); ap.add_argument("--rspeed", type=int, default=0)
    ap.add_argument("--alt", type=int, default=0, help="alternate: train one role for this many iterations against its opponent's recent snapshots, then swap (0 = both at once)")
    ap.add_argument("--recent", type=int, default=10, help="with --alt: opponents drawn from this many most recent snapshots")
    ap.add_argument("--eval_every", type=int, default=25); ap.add_argument("--eval_games", type=int, default=64)
    ap.add_argument("--init", default=""); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(a.threads)
    out = Path(a.out); (out / "ckpt").mkdir(parents=True, exist_ok=True)
    room = {"half": a.half, "walls": [int(x) for x in a.walls.split(",")], "pillars": [int(x) for x in a.pillars.split(",")], "boxes": [int(x) for x in a.boxes.split(",")], "box": [int(x) for x in a.box.split(",")], "T": a.Tgame, "freeze": a.freeze, "dist": [int(x) for x in a.dist.split(",")], "wool": a.wool, "dig": a.dig, "surv": a.surv, "full": a.full, "rspeed": a.rspeed}
    env = Env(a.envs, a.procs, a.seed * 100000, dict(room, script=""))
    ev = Env(32, min(a.procs, 4), a.seed * 100000 + 50000, dict(room, script=""))
    E, O, G, NV = env.E, env.OBS, env.GDIM, env.NVEC; T, L = a.T, a.L; assert T % L == 0
    nets = [Net(O, G, NV) for _ in range(2)]; frozen = [Net(O, G, NV) for _ in range(2)]
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False); nets[0].load_state_dict(ck["tagger"]); nets[1].load_state_dict(ck["runner"])
    opts = [torch.optim.Adam(n.parameters(), lr=a.lr, eps=1e-5) for n in nets]; history = [[], []]
    # who plays each seat in each arena: 0 = learning network of that role, 1 = frozen past checkpoint, 2 = hand-written bot
    who = torch.zeros(E, 2, dtype=torch.long); learner = [0]

    def assign(es):
        for e in es:
            if a.alt:   # learner's seat plays the learning network, the other seat a frozen recent snapshot of its role
                who[e] = 0; who[e, 1 - learner[0]] = 1; continue
            who[e] = 0; r = np.random.rand(); s = np.random.randint(2)
            if r < a.script_share: who[e, s] = 2
            elif history[s] and r < a.script_share + a.pool: who[e, s] = 1
    assign(range(E))
    assert a.script_share == 0, "hand-written training opponents need per-arena script seats in tag_env.js (not built)"
    logf = open(out / "log.csv", "w", newline=""); logw = None; evf = open(out / "eval.csv", "w", newline=""); evw = None
    t0 = time.time(); steps_total = 0; h = torch.zeros(E, 2, HID); first = torch.ones(E, dtype=torch.bool)
    for it in range(a.iters + 1):
        if it % a.eval_every == 0:
            row = {"iter": it, "hours": (time.time() - t0) / 3600}
            w, eps = play(ev, nets[0], None, a.eval_games, dict(room, script="runner", rknow=0)); row["tagger_vs_script"] = w; row["tagger_vs_script_len"] = float(np.mean([e["len"] / 20 - a.freeze for e in eps]))
            w, eps = play(ev, None, nets[1], a.eval_games, dict(room, script="tagger")); row["runner_vs_script"] = 1 - w; row["runner_vs_script_len"] = float(np.mean([e["len"] / 20 - a.freeze for e in eps]))
            w, eps = play(ev, nets[0], nets[1], a.eval_games, dict(room, script="")); row["tagger_vs_runner"] = w; row["net_len"] = float(np.mean([e["len"] / 20 - a.freeze for e in eps]))
            for k in ("placed0", "placed1", "broken0", "broken1"): row["net_" + k] = float(np.mean([e[k] for e in eps]))
            if evw is None: evw = csv.DictWriter(evf, fieldnames=list(row)); evw.writeheader()
            evw.writerow(row); evf.flush(); print("EVAL", json.dumps({k: round(v, 3) for k, v in row.items()}), flush=True)
            torch.save({"tagger": nets[0].state_dict(), "runner": nets[1].state_dict(), "iter": it, "args": vars(a)}, out / "ckpt" / f"it{it:04d}.pt")
        if it == a.iters: break
        if a.alt:
            ln = (it // a.alt) % 2
            if ln != learner[0] or it == 0:
                learner[0] = ln; history[1 - ln].append(copy.deepcopy(nets[1 - ln].state_dict()))   # the side that stops learning: its final brain joins the opponent pool
                assign(range(E)); h.zero_(); first[:] = True
            op = 1 - ln; pool = history[op][-a.recent:]; frozen[op].load_state_dict(pool[np.random.randint(len(pool))])
        else:
            for s in range(2):
                if history[s]: frozen[s].load_state_dict(history[s][np.random.randint(len(history[s]))])
        B = {"obs": torch.zeros(T + 1, E, 2, O), "gs": torch.zeros(T + 1, E, G), "who": torch.zeros(T + 1, E, 2, dtype=torch.long), "act": torch.zeros(T, E, 2, len(NV), dtype=torch.long),
             "logp": torch.zeros(T, E, 2), "rew": torch.zeros(T, E, 2), "done": torch.zeros(T, E, dtype=torch.bool), "first": torch.zeros(T + 1, E, dtype=torch.bool), "h0": torch.zeros(T // L, E, 2, HID)}
        eps_all = []; tr = time.time()
        with torch.no_grad():
            for t in range(T + 1):
                B["obs"][t] = env.obs; B["gs"][t] = env.gs; B["who"][t] = who; B["first"][t] = first
                if t == T: break
                if t % L == 0: B["h0"][t // L] = h
                act = torch.zeros(E, 2, len(NV), dtype=torch.long)
                for s in range(2):
                    for k, net in ((0, nets[s]), (1, frozen[s])):
                        m = who[:, s] == k
                        if m.any():
                            lo, h2 = net.act(env.obs[m, s], h[m, s]); ac, lp = sample(lo); act[m, s] = ac; B["logp"][t][m, s] = lp; h[m, s] = h2
                rew, gdone, eps = env.step(act)
                B["act"][t] = act; B["rew"][t] = rew; B["done"][t] = gdone; first = gdone.clone()
                for e in eps: e.update(iter=it, who=who[e["e"]].tolist()); eps_all.append(e)
                if gdone.any(): h[gdone] = 0; assign(torch.nonzero(gdone).flatten().tolist())
        t_roll = time.time() - tr; tu = time.time(); stats = {}
        for s in range(2):
            net, opt = nets[s], opts[s]; M = B["who"][:T, :, s] == 0
            if not M.any(): continue
            X = B["obs"][:, :, s]
            with torch.no_grad():
                V = net.value(X, B["gs"]); adv = torch.zeros(T, E); last = torch.zeros(E)
                for t in reversed(range(T)):
                    nd = (~B["done"][t]).float(); delta = B["rew"][t, :, s] + a.gamma * V[t + 1] * nd - V[t]
                    last = (delta + a.gamma * a.lam * nd * last) * M[t].float(); adv[t] = last
                ret = adv + V[:T]
            ch = lambda x: x.reshape(T // L, L, E, *x.shape[2:]).transpose(1, 2).reshape(-1, L, *x.shape[2:])   # (T,E,...) -> (chunks, L, ...)
            cM = ch(M); keep = cM.any(1)
            cX, cA, cLP, cAdv, cRet, cG = ch(X[:T])[keep], ch(B["act"][:, :, s])[keep], ch(B["logp"][:, :, s])[keep], ch(adv)[keep], ch(ret)[keep], ch(B["gs"][:T])[keep]
            cF = ch(B["first"][:T])[keep]; cM = cM[keep]; cH = B["h0"][:, :, s].reshape(-1, HID)[keep]
            mu, sd = cAdv[cM].mean(), cAdv[cM].std() + 1e-8; nC = len(cX); pl = vl = en = 0.0; k = 0
            for _ in range(a.epochs):
                perm = torch.randperm(nC)
                for b in range(a.mbs):
                    ix = perm[b * nC // a.mbs:(b + 1) * nC // a.mbs]
                    if len(ix) == 0: continue
                    hh = cH[ix]; m = cM[ix]; lps, ents = [], []
                    for l in range(L):
                        if l > 0: hh = hh * (~cF[ix, l]).float()[:, None]
                        lo, h2 = net.act(cX[ix, l], hh); hh = torch.where(m[:, l, None], h2, hh); lp = 0; en_l = 0
                        for q, x in enumerate(lo):
                            d = torch.distributions.Categorical(logits=x); lp = lp + d.log_prob(cA[ix, l, q]); en_l = en_l + d.entropy()
                        lps.append(lp); ents.append(en_l)
                    lp = torch.stack(lps, 1); ent = torch.stack(ents, 1); mf = m.float(); cnt = mf.sum()
                    ratio = (lp - cLP[ix]).exp(); ad = (cAdv[ix] - mu) / sd
                    ploss = -(torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad) * mf).sum() / cnt
                    v = net.value(cX[ix], cG[ix]); vloss = (((v - cRet[ix]) ** 2) * mf).sum() / cnt; eloss = (ent * mf).sum() / cnt
                    opt.zero_grad(); (ploss + 0.5 * vloss - a.ent * eloss).backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                    pl += ploss.item(); vl += vloss.item(); en += eloss.item(); k += 1
            stats[f"{'tagger' if s == 0 else 'runner'}_entropy"] = en / max(1, k); stats[f"{'tagger' if s == 0 else 'runner'}_vloss"] = vl / max(1, k)
        if it % a.snap == 0:
            for s in range(2):
                if not a.alt or s == learner[0]: history[s].append(copy.deepcopy(nets[s].state_dict()))
        steps_total += 2 * T * E
        nn_eps = [e for e in eps_all if e["who"] == [0, 0]] if not a.alt else eps_all   # with --alt every game is learner vs a recent snapshot
        row = {"iter": it, "hours": (time.time() - t0) / 3600, "agent_steps": steps_total, "roll_s": t_roll, "upd_s": time.time() - tu, "games": len(eps_all), "learner": learner[0],
               "tag_share": float(np.mean([e["tag"] for e in nn_eps])) if nn_eps else float("nan"), "len_s": float(np.mean([e["len"] / 20 - a.freeze for e in nn_eps])) if nn_eps else float("nan"),
               "seen_s": float(np.mean([e["seenTicks"] * 2 / 20 for e in nn_eps])) if nn_eps else float("nan"), "min_dist": float(np.mean([e["minDist"] for e in nn_eps])) if nn_eps else float("nan"),
               **{k: float(np.mean([e[k] for e in nn_eps])) if nn_eps else float("nan") for k in ("placed0", "placed1", "broken0", "broken1")}, **stats}
        if logw is None: logw = csv.DictWriter(logf, fieldnames=list(row), extrasaction="ignore"); logw.writeheader()
        logw.writerow(row); logf.flush()
        if it % 5 == 0: print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    for x in (env, ev): x.close()


if __name__ == "__main__":
    main()
