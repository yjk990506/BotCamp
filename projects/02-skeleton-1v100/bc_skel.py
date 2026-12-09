"""Behaviour cloning of the hand-written skeleton teacher (expert_skel.py), with a critic fitted to the skel2 return.

Input: shards from expert_skel.py --record (recorded with --spawn_fix, so every game really starts with 100 skeletons).
Actor: the same RecNet as train_rmappo.py (obs 97 -> MLP -> GRU -> heads move 7 / jump 2 / turn 5 / use 3), trained on whole episodes
(GRU starts from zero at step 0, exactly as in PPO), cross-entropy on the expert's head indices, label smoothing --smooth so no head
becomes fully deterministic (the expert never jumps; PPO must still be able to try it).
Critic: the same critic shape as train_rmappo.py (n_agents 1 -> input = own obs), fitted to the discounted skel2 return of the expert
games (Huber, delta 10, as in PPO), so PPO does not start from a random value function.
Last --val shards are held out: per-head accuracy and value error are reported on them.
Output: <out>/bc.pt in train_rmappo.py's format ({"actor", "critic", "cfg"}) -> train_rmappo.py --init <out>/bc.pt; <out>/bc_log.csv.
"""
import argparse, csv, glob, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from train_rmappo import RecNet

SIZES = [7, 2, 5, 3]
HEADS = ["act_move", "act_jump", "act_turn", "act_use"]


def kite3_rewards(ev, full):
    """kite3 (same rule as skel_env.js REW_MODE 'kite3'): own kill +3, full-charge sword hit +0.3, block +0.1, block then a full-charge
    hit within 2 s +1.0, arrow -0.2, death -2, clear +5. `full`: per step, sword hits made at >= 90% charge."""
    r = np.zeros(len(ev), np.float32); pend = []
    for k, e in enumerate(ev):
        t = k + 1; blk, sw = int(e[10]), int(full[k])
        pend += [t] * blk; pend = [t0 for t0 in pend if t - t0 <= 20]
        combo = min(sw, len(pend)); pend = pend[combo:]
        r[k] = 3 * e[0] + 0.3 * sw + 0.1 * blk + 1.0 * combo - 0.2 * e[2] - (2 if e[5] else 0) + (5 if e[6] else 0)
    return r


def kite2_rewards(ev):
    """kite2 reward recomputed from recorded per-step events (same rule as skel_env.js REW_MODE 'kite2'). Event columns: own kills 0,
    arrow hits 2, died 5, cleared 6, sword hits 7, blocked 10. Time-outs are not in the events (demo games never reach 6000 steps)."""
    r = np.zeros(len(ev), np.float32); pend = []
    for k, e in enumerate(ev):
        t = k + 1; blk, sw = int(e[10]), int(e[7])
        pend += [t] * blk; pend = [t0 for t0 in pend if t - t0 <= 20]
        combo = min(sw, len(pend)); pend = pend[combo:]
        r[k] = e[0] + 0.3 * sw + 0.1 * blk + 1.0 * combo - 0.2 * e[2] - (2 if e[5] else 0) + (5 if e[6] else 0)
    return r


def load(files, gamma, rkey="rewards_skel2"):
    eps = []
    for f in files:
        z = np.load(f)
        e, o = z["episode_id"], z["obs"]
        r = z[rkey] if rkey not in ("kite2", "kite3") else None
        if rkey == "kite3":
            # demos record no per-hit charge; the kiting teacher (k1) presses melee only at full charge: check, then every sword hit counts as full
            mel = z["act_use"] == 1; low = int((z["charge"][mel] < 0.9).sum())
            assert low == 0, f"{f}: {low} melee presses below 90% charge"
        a = np.stack([z[h] for h in HEADS], -1).astype(np.int64)
        cut = np.flatnonzero(np.diff(e) != 0) + 1
        for s, t in zip(np.r_[0, cut], np.r_[cut, len(e)]):
            if rkey == "kite2":
                rr = kite2_rewards(z["events"][s:t])
            elif rkey == "kite3":
                ev = z["events"][s:t]; rr = kite3_rewards(ev, ev[:, 7])
            else:
                rr = r[s:t]
            ret = np.zeros(t - s, np.float32); g = 0.0
            for k in range(t - s - 1, -1, -1):
                g = rr[k] + gamma * g; ret[k] = g
            eps.append((o[s:t], a[s:t], ret))
    return eps


def batch(eps, idx):
    L = max(len(eps[i][0]) for i in idx); B = len(idx)
    O = np.zeros((L, B, eps[idx[0]][0].shape[1]), np.float32); A = np.zeros((L, B, 4), np.int64); R = np.zeros((L, B), np.float32); M = np.zeros((L, B), np.float32)
    for j, i in enumerate(idx):
        o, a, r = eps[i]; n = len(o)
        O[:n, j], A[:n, j], R[:n, j], M[:n, j] = o, a, r, 1
    S = np.zeros((L, B), np.float32); S[0] = 1
    return map(torch.from_numpy, (O, A, R, M, S))


def run(actor, critic, eps, idx, smooth, train, opt=None):
    O, A, R, M, S = batch(eps, idx)
    h0 = torch.zeros(len(idx), actor.hid)
    logits = actor.seq(O, h0, S)
    (v,) = critic.seq(O, h0.clone(), S); v = v.squeeze(-1)
    den = M.sum()
    ce = sum((nn.functional.cross_entropy(lg.reshape(-1, k), A[..., j].reshape(-1), reduction="none", label_smoothing=smooth).reshape(M.shape) * M).sum() / den
             for j, (lg, k) in enumerate(zip(logits, SIZES)))
    vl = (nn.functional.huber_loss(v, R, reduction="none", delta=10.0) * M).sum() / den
    if train:
        opt.zero_grad(); (ce + 0.5 * vl).backward()
        nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 10.0); opt.step()
    acc = [float(((lg.argmax(-1) == A[..., j]).float() * M).sum() / den) for j, lg in enumerate(logits)]
    ce, vl = ce.detach(), vl.detach()
    return float(ce), float(vl), acc, float(((v - R).abs() * M).sum() / den), float(den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/expert_demos/spawn_fix")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64, help="episodes per batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--val", type=int, default=3, help="last N shards held out")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rew_key", default="rewards_skel2", help="return target for the critic: rewards_skel2 | env_reward (the reward the run was recorded with)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "bc_args.txt").write_text(str(vars(a)))
    files = sorted(glob.glob(f"{a.data}/shard_*.npz"))
    tr, va = load(files[:-a.val], a.gamma, a.rew_key), load(files[-a.val:], a.gamma, a.rew_key)
    D = tr[0][0].shape[1]
    print(f"train {len(tr)} games {sum(len(e[0]) for e in tr)} steps | val {len(va)} games {sum(len(e[0]) for e in va)} steps", flush=True)
    actor, critic = RecNet(D, SIZES, a.hid), RecNet(D, [1], a.hid, head_gain=1.0)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=a.lr, eps=1e-5)
    # sort-ish by length inside random buckets so padding stays small
    f = open(out / "bc_log.csv", "w", newline=""); w = csv.writer(f)
    w.writerow(["epoch", "wall_s", "tr_ce", "tr_vl", "va_ce", "va_vl", "va_acc_move", "va_acc_jump", "va_acc_turn", "va_acc_use", "va_v_mae"])
    t0, best = time.time(), 1e9
    save = lambda p: torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(),
                                 "cfg": {"obs": D, "n_agents": 1, "sizes": SIZES, "hid": a.hid, "gdim": 0}}, p)
    for ep in range(1, a.epochs + 1):
        lr = a.lr * (0.5 * (1 + np.cos(np.pi * (ep - 1) / a.epochs)))
        for g in opt.param_groups: g["lr"] = lr
        perm = np.random.permutation(len(tr)); chunks = [perm[i:i + a.bs * 8] for i in range(0, len(perm), a.bs * 8)]
        tce = tvl = tn = 0.0
        for c in chunks:
            c = c[np.argsort([len(tr[i][0]) for i in c])]
            for b in np.random.permutation(len(c) // a.bs + (len(c) % a.bs > 0)):
                ce, vl, _, _, n = run(actor, critic, tr, c[b * a.bs:(b + 1) * a.bs], a.smooth, True, opt)
                tce += ce * n; tvl += vl * n; tn += n
        with torch.no_grad():
            vi = np.argsort([len(e[0]) for e in va]); R = [run(actor, critic, va, vi[i:i + 128], a.smooth, False) for i in range(0, len(vi), 128)]
        N = sum(r[4] for r in R); vce = sum(r[0] * r[4] for r in R) / N; vvl = sum(r[1] * r[4] for r in R) / N
        acc = [sum(r[2][j] * r[4] for r in R) / N for j in range(4)]; mae = sum(r[3] * r[4] for r in R) / N
        w.writerow([ep, round(time.time() - t0), round(tce / tn, 4), round(tvl / tn, 4), round(vce, 4), round(vvl, 4)] + [round(x, 3) for x in acc] + [round(mae, 3)]); f.flush()
        print(f"ep {ep} {time.time()-t0:.0f}s lr {lr:.1e} train ce {tce/tn:.3f} vl {tvl/tn:.3f} | val ce {vce:.3f} vl {vvl:.3f} acc move {acc[0]:.3f} jump {acc[1]:.3f} turn {acc[2]:.3f} use {acc[3]:.3f} v_mae {mae:.2f}", flush=True)
        save(out / f"bc_ep{ep:02d}.pt")
        if vce < best: best = vce; save(out / "bc.pt")
    print("done; best val ce", round(best, 4), flush=True)


if __name__ == "__main__":
    main()
