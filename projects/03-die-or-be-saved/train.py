"""Independent PPO for the duel: Red and Blue each have their own network (policy and value), nothing is shared, and each learns
from its own observations and its own reward while playing the other's current network.

Usage: python train.py --out runs/duel --init_red models/0_start.pt
Writes <out>/log.csv (one row per round), <out>/episodes.csv (one row per game), <out>/policy.pt, <out>/ckpt/itNNNN.pt (it0000 = start).
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from games.duel import Duel, EP_COLS, summary


class Policy(nn.Module):
    def __init__(self, obs_dim, n_actions, hid=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        self.pi = nn.Linear(hid, n_actions)
        self.v = nn.Linear(hid, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


class RolePolicy(nn.Module):
    """One network per bot: nets[0] = Red, nets[1] = Blue. Input (..., 2, obs) -> logits (..., 2, actions), values (..., 2)."""
    def __init__(self, obs_dim, n_actions, n=2):
        super().__init__()
        self.na = n_actions
        self.nets = nn.ModuleList([Policy(obs_dim, n_actions) for _ in range(n)])

    def forward(self, x):
        outs = [net(x[..., j, :]) for j, net in enumerate(self.nets)]
        return torch.stack([o[0] for o in outs], -2), torch.stack([o[1] for o in outs], -1)

    def flat(self, x, r):   # flattened samples x, each with its bot index r
        logits = torch.zeros(len(x), self.na); v = torch.zeros(len(x))
        for j, net in enumerate(self.nets):
            k = r == j
            if k.any(): logits[k], v[k] = net(x[k])
        return logits, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--procs", type=int, default=3, help="node processes the rooms are split over")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init_red", help="start Red from the Red network of this model file (Blue starts from a random network)")
    a = ap.parse_args()
    out = Path(a.out); (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "args.txt").write_text(str(vars(a)))
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    env = Duel(n_env=a.envs, procs=a.procs)
    E, N, T, D = a.envs, env.N, a.T, env.OBS
    pol = RolePolicy(D, env.N_ACTIONS)
    if a.init_red:
        full = torch.load(a.init_red, weights_only=True)
        pol.nets[0].load_state_dict({k[len("nets.0."):]: v for k, v in full.items() if k.startswith("nets.0.")}); print("Red from", a.init_red, flush=True)
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    lam, clip, epochs, mb = 0.95, 0.2, 4, 8192
    f = open(out / "log.csv", "w", newline=""); w = csv.writer(f)
    cols = list(summary(env.zero_stats()).keys())
    w.writerow(["iter", "agent_steps", "wall_s", "mean_rew"] + cols)
    ef = open(out / "episodes.csv", "w", newline=""); ew = csv.writer(ef); ew.writerow(["iter"] + EP_COLS)
    t0, steps = time.time(), 0
    torch.save(pol.state_dict(), out / "ckpt" / "it0000.pt")
    for it in range(1, a.iters + 1):
        env.stats = env.zero_stats()
        ob = np.zeros((T, E, N, D), np.float32); ac = np.zeros((T, E, N), np.int64)
        lp = np.zeros((T, E, N), np.float32); vb = np.zeros((T + 1, E, N), np.float32)
        rw = np.zeros((T, E, N), np.float32); dn = np.zeros((T, E, N), np.float32); va = np.zeros((T, E, N), np.float32)
        with torch.no_grad():
            for t in range(T):
                o = env.observe()
                logits, v = pol(torch.from_numpy(o))
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                ob[t], ac[t], lp[t], vb[t] = o, act.numpy(), dist.log_prob(act).numpy(), v.numpy()
                r, d, valid = env.step(act.numpy())
                rw[t], va[t] = r, valid
                dn[t] = np.where(valid > 0, d, 1.0)
            vb[T] = pol(torch.from_numpy(env.observe()))[1].numpy()
        adv = np.zeros_like(rw); last = np.zeros((E, N), np.float32)   # GAE
        for t in reversed(range(T)):
            nt = 1.0 - dn[t]
            delta = rw[t] + a.gamma * vb[t + 1] * nt - vb[t]
            last = delta + a.gamma * lam * nt * last
            adv[t] = last
        ret = adv + vb[:T]
        m = va.reshape(-1) > 0
        O = torch.from_numpy(ob.reshape(-1, D)[m]); A = torch.from_numpy(ac.reshape(-1)[m])
        RI = torch.from_numpy(np.broadcast_to(np.arange(N), (T, E, N)).reshape(-1)[m])
        LP = torch.from_numpy(lp.reshape(-1)[m]); AD = torch.from_numpy(adv.reshape(-1)[m]); RT = torch.from_numpy(ret.reshape(-1)[m])
        for j in range(N):   # advantages normalised per bot
            k = RI == j
            if k.sum() > 1: AD[k] = (AD[k] - AD[k].mean()) / (AD[k].std() + 1e-8)
        n = len(O); steps += n
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, mb):
                j = perm[i:i + mb]
                logits, v = pol.flat(O[j], RI[j])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(A[j]) - LP[j])
                pg = -torch.min(ratio * AD[j], torch.clamp(ratio, 1 - clip, 1 + clip) * AD[j]).mean()
                loss = pg + 0.5 * ((v - RT[j]) ** 2).mean() - 0.01 * dist.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 0.5); opt.step()
        for g in opt.param_groups:
            g["lr"] = a.lr * max(0.1, 1 - it / a.iters)
        s = summary(env.stats)
        w.writerow([it, steps, round(time.time() - t0, 1), round(float(rw[va > 0].mean()), 4)] + [round(s[c], 3) for c in cols]); f.flush()
        for e in env.ep_log: ew.writerow([it] + list(e))
        env.ep_log = []; ef.flush()
        if it % 5 == 0 or it == 1:
            print(f"it {it:4d} {time.time()-t0:6.0f}s rew {rw[va>0].mean():+.4f} " + " ".join(f"{c} {s[c]:.3f}" for c in cols[:6]), flush=True)
        torch.save(pol.state_dict(), out / "policy.pt")
        if it in (1, 10, 25, 50) or it % 50 == 0:
            torch.save(pol.state_dict(), out / "ckpt" / f"it{it:04d}.pt")


if __name__ == "__main__":
    main()
