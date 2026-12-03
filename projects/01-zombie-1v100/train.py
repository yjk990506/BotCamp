"""Shared-policy PPO (every agent runs the same network).

Usage: python train.py --game mczombie --envs 8 --kw '{...}' --iters N --out runs/<name>
Writes <out>/log.csv, <out>/episodes.csv (one row per finished episode), <out>/policy.pt, <out>/ckpt/itNNNN.pt (it0000 = start)
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import importlib


class Policy(nn.Module):
    def __init__(self, obs_dim, hid=256, n_actions=9):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        self.pi = nn.Linear(hid, n_actions)
        self.v = nn.Linear(hid, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--game", required=True)
    ap.add_argument("--kw", default="{}", help="JSON of game settings")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="start from this policy.pt; extra actions get new rows with a low bias")
    a = ap.parse_args()
    out = Path(a.out); (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "args.txt").write_text(str(vars(a)))
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    mod = importlib.import_module(f"games.{a.game}")
    import json
    env = getattr(mod, a.game.capitalize())(n_env=a.envs, seed=a.seed, **json.loads(a.kw))
    summary = mod.summary
    E, N, T, D = a.envs, env.N, a.T, env.OBS
    pol = Policy(D, n_actions=env.N_ACTIONS)
    if a.init:
        sd = torch.load(a.init); k = sd["pi.weight"].shape[0]
        if k < env.N_ACTIONS:
            w0, b0 = pol.pi.weight.data.clone(), pol.pi.bias.data.clone()
            w0[:k], b0[:k] = sd["pi.weight"], sd["pi.bias"]; w0[k:] *= 0.1; b0[k:] = -3.0
            sd["pi.weight"], sd["pi.bias"] = w0, b0
        pol.load_state_dict(sd)
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    lam, clip, epochs, mb = 0.95, 0.2, 4, 8192
    f = open(out / "log.csv", "w", newline="")
    w = csv.writer(f)
    cols = list(summary(env._zero_stats(), env.N).keys())
    w.writerow(["iter", "agent_steps", "wall_s", "mean_rew"] + cols)
    t0, steps = time.time(), 0
    torch.save(pol.state_dict(), out / "ckpt" / "it0000.pt")   # untrained (or the --init policy): "attempt 1" footage
    ef = open(out / "episodes.csv", "a", newline=""); ew = csv.writer(ef)
    if ef.tell() == 0: ew.writerow(["iter", "kills", "steps", "died", "cleared", "hits"])
    for it in range(1, a.iters + 1):
        env.stats = env._zero_stats()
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
                r, d, valid, _ = env.step(act.numpy())
                rw[t], va[t] = r, valid
                dn[t] = np.where(valid > 0, d, 1.0)
            vb[T] = pol(torch.from_numpy(env.observe()))[1].numpy()
        adv = np.zeros_like(rw); last = np.zeros((E, N), np.float32)
        for t in reversed(range(T)):
            nt = 1.0 - dn[t]
            delta = rw[t] + a.gamma * vb[t + 1] * nt - vb[t]
            last = delta + a.gamma * lam * nt * last
            adv[t] = last
        ret = adv + vb[:T]
        m = va.reshape(-1) > 0
        O = torch.from_numpy(ob.reshape(-1, D)[m]); A = torch.from_numpy(ac.reshape(-1)[m])
        LP = torch.from_numpy(lp.reshape(-1)[m]); AD = torch.from_numpy(adv.reshape(-1)[m])
        AD = (AD - AD.mean()) / (AD.std() + 1e-8); RT = torch.from_numpy(ret.reshape(-1)[m])
        n = len(O); steps += n
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, mb):
                j = perm[i:i + mb]
                logits, v = pol(O[j])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(A[j]) - LP[j])
                pg = -torch.min(ratio * AD[j], torch.clamp(ratio, 1 - clip, 1 + clip) * AD[j]).mean()
                loss = pg + 0.5 * ((v - RT[j]) ** 2).mean() - 0.01 * dist.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 0.5); opt.step()
        for g in opt.param_groups:
            g["lr"] = a.lr * max(0.1, 1 - it / a.iters)
        s = summary(env.stats, N)
        w.writerow([it, steps, round(time.time() - t0, 1), round(float(rw[va > 0].mean()), 4)] + [round(s[c], 3) for c in cols])
        f.flush()
        for e in getattr(env, "ep_log", []): ew.writerow([it] + list(e))
        if hasattr(env, "ep_log"): env.ep_log = []; ef.flush()
        if it % 5 == 0 or it == 1:
            print(f"it {it:4d} {time.time()-t0:6.0f}s rew {rw[va>0].mean():+.4f} " +
                  " ".join(f"{c[:6]} {s[c]:.3f}" for c in cols), flush=True)
        torch.save(pol.state_dict(), out / "policy.pt")
        if it in (1, 10, 25, 50) or it % 50 == 0:
            torch.save(pol.state_dict(), out / "ckpt" / f"it{it:04d}.pt")


if __name__ == "__main__":
    main()
