"""BLIND + GHOST: training. Grid copy of the magma crossing (no Minecraft server needed); the games in the video were replayed in Minecraft afterwards.

Game: field W x L cells, a fresh random field every game (a zig-zag safe path + mines on about half of the other cells).
The blind bot starts in front of the field (row -1) and must reach the far side (row L). It knows only its own cell, the time,
and the last two signals. The ghost sees the mines and the blind bot's cell and each step sends one of K signals or nothing.
A signal sent at step t reaches the blind bot at step t+1 (--delay 1, default) or in the same step (--delay 0). Stepping on a mine: explosion, back to the start.
Team reward: +1 on reaching the far side, -mine per mine, -0.01 per step, +prog for each row reached for the first time in a game.
--curr N: mine density grows linearly from 0.1 to --dens over the first N iterations. Game ends at the far side or after T steps.

Learning: PPO, two actors (blind GRU-free MLP on its own observation, ghost MLP), one critic on the full state (training only).
--mute 1: the blind bot never receives the signals (baseline: what can it do alone?).
--script_ghost 1 / --script_blind 1: replace one side by a hand-written partner that uses a fixed code (tests whether each half can learn alone).
--ego 1: the ghost sees the mines around the blind bot (centred view) instead of the whole field as a flat list.
--mix 1: each game draws its own mine density between 0.1 and --dens (instead of one density for all games).
--pad 1: the start is a single cell; the blind bot cannot wander sideways along the start row.
--possig L: extra ghost loss -L * (H(mean signal over the batch) - mean H(signal | state)); pushes against one constant signal.
--edge 1: lava on both sides and around the one-cell start pad: stepping off the path sideways, or off the pad (sideways / back), or back from row 0 beside the pad = death, back to the start (needs --pad 1).
--nonull 1: the ghost has no "nothing" signal: every step it shows one of its K colours.
--sep 1: PPO with one clipped ratio per bot (blind, ghost) instead of one joint ratio.
--dial 1: the ghost is not trained by its own policy gradient but through the blind bot's loss (straight-through Gumbel-softmax message, same-step delivery).
Usage: python train.py --out runs/<name> --iters 400 [--mute 1] [--seed 1]
Writes <out>/log.csv and <out>/final.pt
"""
import argparse, csv, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class Field:
    def __init__(self, E, W, L, T, K, dens, mute, seed, mine=0.3, prog=0.0, hist=2, acts=0, ego=0, view=3, mix=0, pad=0, edge=0):
        self.edge = edge
        self.H, self.acts, self.ego, self.view, self.mix, self.pad = hist, acts, ego, view, mix, pad; self.lact = np.zeros((E, hist), int)
        self.E, self.W, self.L, self.T, self.K, self.dens, self.mute, self.mine, self.prog = E, W, L, T, K, dens, mute, mine, prog
        self.best = np.full(E, -1); self.nxt = np.zeros((E, L + 1, W), int)
        self.rng = np.random.default_rng(seed)
        self.mines = np.zeros((E, L, W), bool); self.x = np.zeros(E, int); self.z = np.zeros(E, int); self.t = np.zeros(E, int)
        self.tok = np.zeros((E, hist), int)   # last signals received, newest first (0 = none)
        for e in range(E): self._reset(e)

    def _new_field(self):
        W, L, r = self.W, self.L, self.rng; safe = np.zeros((L, W), bool); x = W // 2; z = -1
        while z < L - 1:
            z2 = min(L - 1, z + int(r.integers(2, 4))); safe[z + 1:z2 + 1, x] = True; z = z2
            if z >= L - 1: break
            x2 = int(r.choice([k for k in range(W) if abs(k - x) >= 2])); safe[z, min(x, x2):max(x, x2) + 1] = True; x = x2
        d = r.uniform(0.1, self.dens) if self.mix else self.dens   # --mix 1: every game draws its own density in [0.1, dens]
        return (~safe) & (r.random((L, W)) < d)

    def _plan(self, e):   # best next move from every cell to the far side over safe cells (breadth-first from the goal): 1 fwd, 2 back, 3 left, 4 right
        W, L = self.W, self.L; dist = np.full((L + 2, W), 999); nxt = np.zeros((L + 2, W), int); dist[L + 1, :] = 0; q = [(L + 1, x) for x in range(W)]
        for zz, xx in q:
            for mv, dz, dx in ((1, 1, 0), (2, -1, 0), (3, 0, -1), (4, 0, 1)):
                pz, px = zz - dz, xx - dx
                if 0 <= pz <= L and 0 <= px < W and dist[pz, px] == 999 and not (1 <= pz <= L and self.mines[e, pz - 1, px]):
                    dist[pz, px] = dist[zz, xx] + 1; nxt[pz, px] = mv; q.append((pz, px))
        self.nxt[e] = nxt[:L + 1]

    def script_token(self):   # hand-written ghost: 1 = go forward, 2 = turn left, 3 = turn right, 0 = otherwise
        mv = self.nxt[np.arange(self.E), self.z + 1, self.x]; return np.array([0, 1, 0, 2, 3])[mv]

    def _reset(self, e):
        self.mines[e] = self._new_field(); self._plan(e); self.x[e] = self.W // 2; self.z[e] = -1; self.t[e] = 0; self.tok[e] = 0; self.lact[e] = 0; self.best[e] = -1

    def obs(self):
        E, W, L = self.E, self.W, self.L
        pos = np.zeros((E, W * (L + 1)), np.float32); pos[np.arange(E), (self.z + 1) * W + self.x] = 1
        H = self.H; tk = np.zeros((E, H, self.K + 1), np.float32)
        if not self.mute: tk[np.arange(E)[:, None], np.arange(H)[None], self.tok] = 1
        else: tk[:, :, 0] = 1
        tt = (self.t / self.T)[:, None].astype(np.float32)
        parts = [pos, tk.reshape(E, -1), tt]
        if self.acts:   # the blind bot's own last moves (0 = none yet, 1..5 = move + 1)
            la = np.zeros((E, H, 6), np.float32); la[np.arange(E)[:, None], np.arange(H)[None], self.lact] = 1; parts.append(la.reshape(E, -1))
        blind = np.concatenate(parts, 1)
        if self.ego:   # the ghost's view centred on the blind bot: mines and the field edge, 13 cells wide (whole width) x rows -1..+3
            dzs, dxs = np.arange(-1, self.view + 1), np.arange(-(W - 1), W)
            sh = (E, len(dzs), len(dxs)); zz = np.broadcast_to(self.z[:, None, None] + dzs[None, :, None], sh); xx = np.broadcast_to(self.x[:, None, None] + dxs[None, None, :], sh)
            inside = (zz >= 0) & (zz < L) & (xx >= 0) & (xx < W)
            m = np.zeros(inside.shape, np.float32); e_, i_, j_ = np.where(inside)
            m[e_, i_, j_] = self.mines[e_, zz[e_, i_, j_], xx[e_, i_, j_]]
            edge = ((xx < 0) | (xx >= W)).astype(np.float32) ;  goal = (zz >= L).astype(np.float32)
            ghost = np.concatenate([m.reshape(E, -1), edge.reshape(E, -1), goal.reshape(E, -1), pos, tt], 1)
        else:
            ghost = np.concatenate([self.mines.reshape(E, -1).astype(np.float32), pos, tt], 1)
        return blind, ghost

    def step(self, a_blind, a_ghost):
        # blind moves: 0 stay, 1 forward, 2 back, 3 left (-x), 4 right (+x)
        dx = np.array([0, 0, 0, -1, 1])[a_blind]; dz = np.array([0, 1, -1, 0, 0])[a_blind]
        x0, z0 = self.x + dx, self.z + dz
        fell = np.zeros(self.E, bool)
        if self.edge:   # lava around the path and around the one-cell start pad
            fell = (x0 < 0) | (x0 >= self.W) | (z0 < -1) | ((z0 == -1) & (x0 != self.W // 2))
        x = np.clip(x0, 0, self.W - 1); z = np.clip(z0, -1, self.L)
        if self.pad: x = np.where(z == -1, self.W // 2, x)   # --pad 1: the start is a one-cell pad (no walking sideways along the start row)
        r = np.full(self.E, -0.01, np.float32); boom = np.zeros(self.E, bool); win = z >= self.L
        inf = (z >= 0) & (z < self.L)
        boom[inf] = self.mines[np.where(inf)[0], z[inf], x[inf]]
        boom |= fell; win &= ~fell
        r[boom] -= self.mine; r[win] += 1.0
        nb = np.maximum(self.best, np.where(boom, -1, z)); r += self.prog * (nb - self.best); self.best = nb
        x[boom] = self.W // 2; z[boom] = -1
        self.x, self.z = x, z; self.t += 1
        self.tok[:, 1:] = self.tok[:, :-1].copy(); self.tok[:, 0] = a_ghost
        self.lact[:, 1:] = self.lact[:, :-1].copy(); self.lact[:, 0] = a_blind + 1
        done = win | (self.t >= self.T)
        info = dict(win=win.copy(), boom=boom.copy(), done=done.copy(), t=self.t.copy())
        for e in np.where(done)[0]: self._reset(e)
        return r, done, info


def mlp(i, o, h=256): return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


def main():
    ap = argparse.ArgumentParser()
    for k, v in dict(out="runs/x", iters=400, seed=1, envs=256, steps=128, W=7, L=11, T=80, K=3, dens=0.5, mute=0, lr=3e-4, ent=0.01,
                     epochs=4, mb=4, gamma=0.99, lam=0.95, threads=2, mine=0.3, prog=0.0, curr=0, delay=1, hist=2, acts=0, dial=0, tau=1.0, script_ghost=0, script_blind=0, ego=0, view=3, mix=0, pad=0, possig=0.0, edge=0, nonull=0, sep=0, ckevery=100).items():
        ap.add_argument("--" + k, type=type(v), default=v)
    A = ap.parse_args()
    if A.dial: A.delay = 0
    torch.manual_seed(A.seed); torch.set_num_threads(A.threads)
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    env = Field(A.envs, A.W, A.L, A.T, A.K, A.dens, A.mute, A.seed, A.mine, A.prog, A.hist, A.acts, A.ego, A.view, A.mix, A.pad, A.edge)
    bo, go = env.obs(); nb, ng = bo.shape[1], go.shape[1]
    blind, ghost, critic = mlp(nb, 5), mlp(ng, A.K + 1), mlp(nb + ng, 1)
    opt = torch.optim.Adam([*blind.parameters(), *ghost.parameters(), *critic.parameters()], lr=A.lr)
    f = open(out / "log.csv", "w", newline=""); wr = csv.writer(f)
    wr.writerow(["iter", "dens", "games", "win_rate", "mines_per_game", "steps_per_win", "listen_mi_bits", "signal_rate", "ent_blind", "ent_ghost", "sec"])
    t0 = time.time(); games = 0
    for it in range(A.iters):
        if A.curr: env.dens = 0.1 + (A.dens - 0.1) * min(1.0, it / A.curr)
        B = {k: [] for k in "bo go ab ag lp v r d gn lpb lpg".split()}; W = Bm = G = 0; steps_win = []
        pair = np.zeros((A.K + 1, 5))
        for s in range(A.steps):
            bo, go = env.obs(); go_t = torch.tensor(go)
            with torch.no_grad():
                lg = ghost(go_t)
                if A.nonull: lg[:, 0] = -1e9
                dg = torch.distributions.Categorical(logits=lg)
                if A.dial: gn = -torch.log(-torch.log(torch.rand_like(lg).clamp(1e-9, 1 - 1e-9))); ag = (lg + gn).argmax(1)
                else: ag = dg.sample()
                if A.script_ghost: ag = torch.tensor(env.script_token())
            if A.delay == 0:   # the signal reaches the blind bot in the same step: it sees [this step's signal, the previous one]
                old = env.tok.copy(); env.tok[:, 1:] = env.tok[:, :-1].copy(); env.tok[:, 0] = ag.numpy(); bo, _ = env.obs(); env.tok = old
            tok_seen = ag.numpy() if A.delay == 0 else env.tok[:, 0].copy()
            bo_t = torch.tensor(bo)
            with torch.no_grad():
                db = torch.distributions.Categorical(logits=blind(bo_t)); ab = db.sample(); v = critic(torch.cat([bo_t, go_t], 1)).squeeze(1)
                if A.script_blind: ab = torch.tensor(np.array([0, 1, 3, 4])[ag.numpy()])   # hand-written listener: 1 forward, 2 left, 3 right, 0 stay
            r, d, info = env.step(ab.numpy(), ag.numpy())
            if not A.mute: np.add.at(pair, (tok_seen, ab.numpy()), 1)
            for k, x in zip("bo go ab ag lp v r d".split(), [bo_t, go_t, ab, ag, (0 if A.script_blind else db.log_prob(ab)) + (0 if (A.dial or A.script_ghost) else dg.log_prob(ag)), v, torch.tensor(r), torch.tensor(d, dtype=torch.float32)]): B[k].append(x)
            B["lpb"].append(db.log_prob(ab)); B["lpg"].append(dg.log_prob(ag))
            if A.dial: B["gn"].append(gn)
            G += info["done"].sum(); W += info["win"].sum(); Bm += info["boom"].sum(); steps_win += list(info["t"][info["win"]])
        games += G
        with torch.no_grad():
            bo, go = env.obs(); last = critic(torch.cat([torch.tensor(bo), torch.tensor(go)], 1)).squeeze(1)
        R, D, V = torch.stack(B["r"]), torch.stack(B["d"]), torch.stack(B["v"]); adv = torch.zeros_like(R); g = 0
        for s in reversed(range(A.steps)):
            nv = last if s == A.steps - 1 else V[s + 1]
            delta = R[s] + A.gamma * nv * (1 - D[s]) - V[s]; g = delta + A.gamma * A.lam * (1 - D[s]) * g; adv[s] = g
        ret = (adv + V).flatten(); adv = adv.flatten(); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        BO, GO = torch.cat(B["bo"]), torch.cat(B["go"]); AB, AG, LP = torch.cat(B["ab"]), torch.cat(B["ag"]), torch.cat(B["lp"]); LPB, LPG = torch.cat(B["lpb"]), torch.cat(B["lpg"])
        n = len(ret); eb = eg = 0; P = A.W * (A.L + 1); GN = torch.cat(B["gn"]) if A.dial else None
        for ep in range(A.epochs):
            perm = torch.randperm(n)
            for idx in perm.chunk(A.mb):
                lg = ghost(GO[idx])
                if A.nonull: lg = torch.cat([torch.full_like(lg[:, :1], -1e9), lg[:, 1:]], 1)
                dg = torch.distributions.Categorical(logits=lg)
                if A.dial:   # the ghost is trained through the blind bot's loss: straight-through Gumbel-softmax message (DIAL-style)
                    z = lg + GN[idx]; y = torch.softmax(z / A.tau, 1); hard = torch.nn.functional.one_hot(z.argmax(1), A.K + 1).float()
                    bo2 = BO[idx].clone(); bo2[:, P:P + A.K + 1] = hard + y - y.detach()
                    db = torch.distributions.Categorical(logits=blind(bo2)); lp = db.log_prob(AB[idx])
                else:
                    db = torch.distributions.Categorical(logits=blind(BO[idx])); lp = (0 if A.script_blind else db.log_prob(AB[idx])) + (0 if A.script_ghost else dg.log_prob(AG[idx]))
                if A.sep and not (A.dial or A.script_blind or A.script_ghost):   # one clipped ratio per bot
                    pl = 0
                    for lpk, LPk in ((db.log_prob(AB[idx]), LPB[idx]), (dg.log_prob(AG[idx]), LPG[idx])):
                        rk = (lpk - LPk).exp(); pl = pl - torch.min(rk * adv[idx], rk.clamp(0.8, 1.2) * adv[idx]).mean()
                else:
                    ratio = (lp - LP[idx]).exp()
                    pl = -torch.min(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]).mean()
                vl = (critic(torch.cat([BO[idx], GO[idx]], 1)).squeeze(1) - ret[idx]).pow(2).mean()
                e1, e2 = db.entropy().mean(), dg.entropy().mean(); eb, eg = e1.item(), e2.item()
                loss = pl + 0.5 * vl - A.ent * (e1 + (0 if A.dial else e2))
                if A.possig:   # --possig L: reward the ghost for using its signals in a state-dependent way: entropy of the batch-average signal minus the average per-state entropy
                    pm = dg.probs.mean(0); loss = loss - A.possig * (-(pm * pm.clamp_min(1e-8).log()).sum() - e2)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(blind.parameters(), 0.5); nn.utils.clip_grad_norm_(ghost.parameters(), 0.5); opt.step()
        # how much the blind bot's move depends on the last signal (mutual information, bits); 0 = it ignores the ghost
        p = pair / max(pair.sum(), 1); pt, pa = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
        mi = float(np.nansum(p * np.log2(p / (pt @ pa + 1e-12) + 1e-12))) if pair.sum() else 0.0
        sig = float(torch.cat(B["ag"]).ne(0).float().mean())
        wr.writerow([it, round(env.dens, 3), games, round(W / max(G, 1), 4), round(Bm / max(G, 1), 3), round(float(np.mean(steps_win)) if steps_win else -1, 1), round(mi, 4), round(sig, 3),
                     round(eb, 3), round(eg, 3), round(time.time() - t0)]); f.flush()
        if it % A.ckevery == 0: (out / "ckpt").mkdir(exist_ok=True); torch.save(dict(blind=blind.state_dict(), ghost=ghost.state_dict(), args=vars(A)), out / "ckpt" / f"it{it:04d}.pt")
        if it % 25 == 0 or it == A.iters - 1:
            print(f"it {it} games {games} win {W/max(G,1):.3f} mines/game {Bm/max(G,1):.2f} MI {mi:.3f} sig {sig:.2f} {time.time()-t0:.0f}s", flush=True)
    torch.save(dict(blind=blind.state_dict(), ghost=ghost.state_dict(), critic=critic.state_dict(), args=vars(A)), out / "final.pt")


if __name__ == "__main__":
    main()
