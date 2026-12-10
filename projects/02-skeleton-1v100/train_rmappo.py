"""Recurrent MAPPO with parameter sharing. Written for several bots per arena; here there is one bot per arena (1 vs 100 skeletons).

Compared with plain feed-forward PPO:
- actor: obs -> MLP -> GRU -> one head per action part (move, jump, turn, use) instead of one flat softmax. The GRU state is the memory
  ("that bot hit me a second ago"); it is reset when a new episode starts for the agent.
- critic: centralised. Input = the agent's own observation followed by the other agents' observations in slot order (bot j+1, j+2, ...),
  -> MLP -> GRU -> value (with one bot it is just the bot's own observation). Used only in training: acting needs the actor alone.
- training sequences are consecutive chunks of the rollout (chunk steps t0 .. t0+L-1 of one agent), started from the hidden state the
  agent really had at t0 and reset inside the chunk where an episode starts. Recomputed outputs then equal the acting outputs at update 0.
- orthogonal init, small gain on the policy heads, Adam eps 1e-5, Huber value loss, gradient clip 10.

Usage: python train_rmappo.py --game mcskel --envs 24 --kw '{...}' --iters N --out runs/<name>
Writes <out>/log.csv, <out>/episodes.csv, <out>/policy.pt ({"actor", "critic", "cfg"}), <out>/ckpt/itNNNN.pt
"""
import argparse, csv, importlib, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def ortho(m, gain=2 ** 0.5):
    nn.init.orthogonal_(m.weight, gain); nn.init.zeros_(m.bias); return m


class RecNet(nn.Module):
    """in -> Linear -> tanh -> GRU -> heads. heads = list of sizes (actor) or [1] (critic)."""

    def __init__(self, n_in, heads, hid=128, head_gain=0.01):
        super().__init__()
        self.hid, self.heads_n = hid, list(heads)
        self.enc = nn.Sequential(ortho(nn.Linear(n_in, hid)), nn.Tanh(), ortho(nn.Linear(hid, hid)), nn.Tanh())
        self.gru = nn.GRUCell(hid, hid)
        for n, p in self.gru.named_parameters():
            nn.init.orthogonal_(p) if "weight" in n else nn.init.zeros_(p)
        self.heads = nn.ModuleList([ortho(nn.Linear(hid, k), head_gain) for k in heads])

    def step(self, x, h, start):
        """x (B, n_in), h (B, hid), start (B,) 1 where a new episode starts at this step (hidden state is zeroed first)."""
        h = h * (1.0 - start).unsqueeze(-1)
        h = self.gru(self.enc(x), h)
        return [hd(h) for hd in self.heads], h

    def seq(self, x, h0, start):
        """x (L, B, n_in), h0 (B, hid), start (L, B) -> list of head outputs, each (L, B, k)."""
        outs, h = [], h0
        for t in range(x.shape[0]):
            o, h = self.step(x[t], h, start[t]); outs.append(o)
        return [torch.stack([o[k] for o in outs]) for k in range(len(self.heads))]


def central_state(obs):
    """obs (..., N, D) -> (..., N, N*D): for agent j its own obs, then agents j+1, j+2, ... (the same order as the obs slots)."""
    N = obs.shape[-2]
    return np.concatenate([np.roll(obs, -d, axis=-2) for d in range(N)], axis=-1)


def flat_action(parts, sizes):
    """parts (B, 4) = move, jump, turn, use -> the env's flat index (decode in games/mcskel.py: use is the lowest digit)."""
    mv, jp, tn, us = parts[:, 0], parts[:, 1], parts[:, 2], parts[:, 3]
    return ((mv * sizes[1] + jp) * sizes[2] + tn) * sizes[3] + us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatches", type=int, default=2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--game", required=True)
    ap.add_argument("--kw", default="{}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ent_end", type=float, default=None, help="entropy bonus at the last iteration (linear from --ent); default = constant")
    ap.add_argument("--init", default="", help="start from this checkpoint (actor and critic), e.g. to continue under a changed rule")
    ap.add_argument("--init_actor_only", action="store_true", help="with --init: load only the actor, the critic starts fresh")
    ap.add_argument("--stop_after", type=int, default=0, help="end after this many rounds; the lr schedule still follows --iters")
    ap.add_argument("--frozen", default="", help="best-response test: seats 1.. of every room play this fixed checkpoint, only seat 0 learns. "
                    "If seat 0 ends far above an equal share of wins, the fixed policy was exploitable (log column lone_win)")
    a = ap.parse_args()
    out = Path(a.out); (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "args.txt").write_text(str(vars(a)))
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(a.threads)
    mod = importlib.import_module(f"games.{a.game}")
    env = getattr(mod, a.game.capitalize())(n_env=a.envs, seed=a.seed, **json.loads(a.kw))
    E, N, T, D, L = a.envs, env.N, a.T, env.OBS, a.chunk
    assert T % L == 0
    B = E * N
    sizes = [mod.N_MOVE, mod.N_JUMP, mod.N_TURN, env.n_use]
    G = getattr(env, "GDIM", 0) or 0   # whole-arena state, for games that provide one: the critic also sees it (mcskel does not)
    cfg = {"obs": D, "n_agents": N, "sizes": sizes, "hid": a.hid, "gdim": G}
    actor, critic = RecNet(D, sizes, a.hid), RecNet(N * D + G, [1], a.hid, head_gain=1.0)
    def cstate(o):   # critic input per agent: own obs, the other agents' obs, then the whole-arena state
        c = central_state(o).reshape(E, N, N * D)
        if G: c = np.concatenate([c, np.repeat(env.global_state()[:, None, :], N, axis=1)], -1)
        return c.reshape(B, N * D + G)
    if a.init:
        ck0 = torch.load(a.init); actor.load_state_dict(ck0["actor"])
        if a.init_actor_only: print("--init_actor_only: critic starts fresh", flush=True)
        elif ck0["cfg"].get("gdim", 0) == G: critic.load_state_dict(ck0["critic"])
        else: print("--init: critic input changed (whole-room state), critic starts fresh; actor loaded", flush=True)
    frozen = None; lm = np.ones(B, np.float32)
    if a.frozen:
        frozen = RecNet(D, sizes, a.hid); frozen.load_state_dict(torch.load(a.frozen)["actor"]); frozen.eval(); hf = torch.zeros(B, a.hid)
        lm = (np.arange(B) % N == 0).astype(np.float32)   # 1 for the learning seat
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=a.lr, eps=1e-5)
    clip = 0.2
    cols = list(mod.summary(env._zero_stats(), N).keys())
    f = open(out / "log.csv", "w", newline=""); w = csv.writer(f)
    w.writerow(["iter", "agent_steps", "wall_s", "mean_rew", "entropy", "v_loss", "clip_frac", "sync"] + cols)
    ef = open(out / "episodes.csv", "a", newline=""); ew = csv.writer(ef)
    if ef.tell() == 0: ew.writerow(["iter", "skeletons_dead", "steps", "died", "cleared", "skeleton_hurt", "own_kills", "level", "blocks", "combos", "full_hits"])
    save = lambda p: torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "cfg": cfg}, p)
    save(out / "ckpt" / "it0000.pt")
    t0, steps = time.time(), 0
    ha, hc = torch.zeros(B, a.hid), torch.zeros(B, a.hid)
    prev_valid = np.zeros(B, np.float32)   # so the first valid step of every agent counts as an episode start
    for it in range(1, a.iters + 1):
        if a.stop_after and it > a.stop_after: break
        ent_c = a.ent if a.ent_end is None else a.ent + (a.ent_end - a.ent) * (it - 1) / max(1, a.iters - 1)
        env.stats = env._zero_stats(); sync = []
        ob = np.zeros((T, B, D), np.float32); st = np.zeros((T, B, N * D + G), np.float32); ac = np.zeros((T, B, 4), np.int64)
        lp = np.zeros((T, B), np.float32); vb = np.zeros((T + 1, B), np.float32); rw = np.zeros((T, B), np.float32)
        dn = np.zeros((T, B), np.float32); va = np.zeros((T, B), np.float32); start = np.zeros((T, B), np.float32)
        HA, HC = torch.zeros(T, B, a.hid), torch.zeros(T, B, a.hid)
        o = env.observe()
        with torch.no_grad():
            for t in range(T):
                # an agent's episode starts at the first step it is asked to act again after a pause (dead, or the arena was resetting)
                alive_now = (np.abs(o.reshape(B, D)).sum(-1) > 0).astype(np.float32)
                s0 = ((alive_now > 0) & (prev_valid == 0)).astype(np.float32)
                ob[t], st[t], start[t] = o.reshape(B, D), cstate(o), s0
                HA[t], HC[t] = ha, hc
                S0 = torch.from_numpy(s0)
                logits, ha = actor.step(torch.from_numpy(ob[t]), ha, S0)
                (v,), hc = critic.step(torch.from_numpy(st[t]), hc, S0)
                dists = [torch.distributions.Categorical(logits=lg) for lg in logits]
                parts = torch.stack([d.sample() for d in dists], -1)
                if frozen is not None:
                    lf, hf = frozen.step(torch.from_numpy(ob[t]), hf, S0)
                    pf = torch.stack([torch.distributions.Categorical(logits=lg).sample() for lg in lf], -1)
                    parts = torch.where(torch.from_numpy(lm).bool().unsqueeze(-1), parts, pf)
                ac[t], lp[t], vb[t] = parts.numpy(), sum(d.log_prob(parts[:, k]) for k, d in enumerate(dists)).numpy(), v.squeeze(-1).numpy()
                r, d, valid, _ = env.step(flat_action(parts.numpy(), sizes).reshape(E, N))
                rw[t], va[t] = r.reshape(B), valid.reshape(B)
                dn[t] = np.where(va[t] > 0, d.reshape(B), 1.0)
                prev_valid = va[t] * (1.0 - d.reshape(B))   # 0 after the agent's last step of an episode, and while it waits
                sync.append(env.sync); o = env.observe()
            alive_now = (np.abs(o.reshape(B, D)).sum(-1) > 0).astype(np.float32)
            S0 = torch.from_numpy(((alive_now > 0) & (prev_valid == 0)).astype(np.float32))
            vb[T] = critic.step(torch.from_numpy(cstate(o)), hc, S0)[0][0].squeeze(-1).numpy()
        adv = np.zeros_like(rw); last = np.zeros(B, np.float32)
        for t in reversed(range(T)):
            nt = 1.0 - dn[t]
            delta = rw[t] + a.gamma * vb[t + 1] * nt - vb[t]
            last = delta + a.gamma * a.lam * nt * last
            adv[t] = last
        ret = adv + vb[:T]
        lone = (float(((rw > 0.5) * va * lm).sum()), float((dn * va * lm).sum()))   # seat 0: games won, games finished
        va = va * lm                                                              # only the learning seats are trained on
        m = va > 0
        adv_n = (adv - adv[m].mean()) / (adv[m].std() + 1e-8)
        # consecutive chunks: (T, B) -> (L, T/L * B); chunk c of agent b holds steps c*L .. c*L+L-1 of that agent
        def chunks(x):
            x = torch.as_tensor(x)
            return x.reshape(T // L, L, B, *x.shape[2:]).transpose(0, 1).reshape(L, (T // L) * B, *x.shape[2:])
        OB, ST, AC, LP, AD, RT, VA, SS, VO = map(chunks, (ob, st, ac, lp, adv_n, ret, va, start, vb[:T]))
        H0A, H0C = HA[::L].reshape(-1, a.hid), HC[::L].reshape(-1, a.hid)   # hidden state the agent really had at each chunk's first step
        nseq = OB.shape[1]; steps += int(m.sum()); ents, vls, cfs = [], [], []
        for _ in range(a.epochs):
            perm = torch.randperm(nseq)
            for idx in perm.chunk(a.minibatches):
                logits = actor.seq(OB[:, idx], H0A[idx], SS[:, idx])
                (v,) = critic.seq(ST[:, idx], H0C[idx], SS[:, idx]); v = v.squeeze(-1)
                dists = [torch.distributions.Categorical(logits=lg) for lg in logits]
                nlp = sum(d.log_prob(AC[:, idx, k]) for k, d in enumerate(dists)); ent = sum(d.entropy() for d in dists)
                mk = VA[:, idx]; den = mk.sum().clamp(min=1)
                ratio = torch.exp(nlp - LP[:, idx])
                if it == 1 and not ents:   # before any update the recomputed log-probs must equal the acting ones (chunking check)
                    print(f"recompute check: max |logp_new - logp_old| on valid steps = {((nlp - LP[:, idx]).abs() * mk).max().item():.2e}", flush=True)
                pg = -(torch.min(ratio * AD[:, idx], torch.clamp(ratio, 1 - clip, 1 + clip) * AD[:, idx]) * mk).sum() / den
                vl = (nn.functional.huber_loss(v, RT[:, idx], reduction="none", delta=10.0) * mk).sum() / den
                e = (ent * mk).sum() / den
                loss = pg + 0.5 * vl - ent_c * e
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 10.0); opt.step()
                ents.append(e.item()); vls.append(vl.item()); cfs.append((((ratio - 1).abs() > clip).float() * mk).sum().item() / den.item())
        for g in opt.param_groups:
            g["lr"] = a.lr * max(0.1, 1 - it / a.iters)
        s = mod.summary(env.stats, N)
        w.writerow([it, steps, round(time.time() - t0, 1), round(float(rw[m].mean()), 4), round(float(np.mean(ents)), 3), round(float(np.mean(vls)), 4),
                    round(float(np.mean(cfs)), 3), round(float(np.mean(sync)), 2)] + [round(s[c], 3) for c in cols]); f.flush()
        for e_ in env.ep_log: ew.writerow([it] + list(e_))
        env.ep_log = []; ef.flush()
        if it % 5 == 0 or it == 1:
            print(f"it {it:4d} {time.time()-t0:6.0f}s ent {np.mean(ents):.2f} vl {np.mean(vls):.3f} cf {np.mean(cfs):.2f} sync {np.mean(sync):.2f} " +
                  " ".join(f"{c[:6]} {s[c]:.2f}" for c in cols) + (f" lone_win {lone[0]:.0f}/{lone[1]:.0f}" if frozen is not None else ""), flush=True)
        save(out / "policy.pt")
        if it in (1, 10, 25, 50) or it % 50 == 0:
            save(out / "ckpt" / f"it{it:04d}.pt")


if __name__ == "__main__":
    main()
