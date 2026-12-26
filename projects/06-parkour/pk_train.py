"""Course maker vs runner: PAIRED (Dennis et al. 2020) and a domain-randomisation baseline on Minecraft parkour courses.

--mode dr      courses are drawn uniformly at random (75 choices per platform); one runner (the protagonist) trains on them.
--mode paired  a designer builds each course one platform at a time; the protagonist and the designer's own runner
               (antagonist) each run it once; regret = max(0, antagonist return - protagonist return) is the designer's
               only reward (end of its 8 choices) and the antagonist and protagonist train on the normal course reward.
All three are PPO with MLPs (2 x 256, tanh). Logged every iteration; held-out hand-made courses every --eval_every.
"""
import argparse, csv, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
import pk_env as E

HELD_OUT = {   # hand-made test courses, never generated on purpose (each a list of (dz, dx, dy))
    "straight_3gap": [(4, 0, 0)] * 8,
    "straight_4gap": [(5, 0, 0)] * 8,
    "stairs_up": [(2, 0, 1), (3, 0, 1), (2, 0, 1), (3, 0, 1), (2, 0, 1), (3, 0, 1), (2, 0, 1), (3, 0, 1)],
    "zigzag": [(3, 2, 0), (3, -2, 0)] * 4,
    "up_and_side": [(3, 2, 1), (2, -2, 1), (4, 1, 0), (3, -2, 1), (4, 2, -1), (4, 0, 1), (3, -2, 0), (5, 0, 0)],
    "drops_long": [(5, 1, -1), (5, -1, -1), (5, 2, -1), (5, -2, -1)] * 2,
}


def idx(c): return E.CHOICES.index(tuple(c) + (0,) * (len(E.CHOICES[0]) - len(c)))


def mlp(i, o, h=256): return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


class Agent(nn.Module):
    def __init__(self, ni, na):
        super().__init__(); self.pi, self.v = mlp(ni, na), mlp(ni, 1)


def ppo(agent, opt, O, A_, LP, ADV, RET, epochs=4, mb=4, ent=0.01, clip=0.2):
    n = len(RET)
    if n == 0: return 0.0
    ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
    for _ in range(epochs):
        for i in torch.randperm(n).chunk(mb):
            d = torch.distributions.Categorical(logits=agent.pi(O[i]))
            r = (d.log_prob(A_[i]) - LP[i]).exp()
            pl = -torch.min(r * ADV[i], r.clamp(1 - clip, 1 + clip) * ADV[i]).mean()
            vl = (agent.v(O[i]).squeeze(1) - RET[i]).pow(2).mean()
            e = d.entropy().mean()
            opt.zero_grad(); (pl + 0.5 * vl - ent * e).backward(); nn.utils.clip_grad_norm_(agent.parameters(), 0.5); opt.step()
    return float(e.detach())


def run_runner(agent, courses, gamma=0.995, lam=0.95, greedy=False):
    """One run per course. Returns PPO tensors and the Runs object."""
    R = E.Runs(courses); B = R.B
    O, A_, LP, V, RW, D, M = [], [], [], [], [], [], []
    while not R.done.all():
        o = torch.tensor(R.obs()); alive = torch.tensor(~R.done)
        with torch.no_grad():
            d = torch.distributions.Categorical(logits=agent.pi(o)); a = d.probs.argmax(1) if greedy else d.sample(); v = agent.v(o).squeeze(1)
        r, done = R.step(a.numpy())
        O.append(o); A_.append(a); LP.append(d.log_prob(a)); V.append(v); RW.append(torch.tensor(r)); D.append(torch.tensor(done, dtype=torch.float32)); M.append(alive)
    T = len(O); V_, RW_, D_, M_ = torch.stack(V), torch.stack(RW), torch.stack(D), torch.stack(M)
    adv = torch.zeros(T, B); g = torch.zeros(B)
    for t in reversed(range(T)):
        nv = V_[t + 1] if t + 1 < T else torch.zeros(B)
        delta = RW_[t] + gamma * nv * (1 - D_[t]) - V_[t]; g = delta + gamma * lam * (1 - D_[t]) * g; adv[t] = g
    ret = adv + V_
    R.pvl = ((adv.clamp_min(0) * M_).sum(0) / M_.sum(0).clamp_min(1)).numpy()   # positive value loss per course (PLR/ACCEL regret score)
    m = M_.flatten()
    R.cidx = torch.arange(B).repeat(T)[m].numpy()   # which course each kept sample came from
    data = (torch.cat(O)[m], torch.cat(A_)[m], torch.cat(LP)[m], adv.flatten()[m], ret.flatten()[m])
    return data, R


PMODE = ["progress"]


def level_score(agent, courses, reps, N):
    """learnability p(1-p), p = mean progress (platforms reached / N) over reps runs of the current runner"""
    _, R = run_runner(agent, [c for c in courses for _ in range(reps)])
    p = ((R.best == N) if PMODE[0] == "success" else (R.best / N)).reshape(len(courses), reps).mean(1)
    return p * (1 - p)


def set_env(name):
    """switch the course/runner environment module (pk_env = v1 floating blocks, pk_env2 = with walls and ceilings)"""
    global E
    import importlib
    E = importlib.import_module(name)
    return E


def held_out():
    return {**HELD_OUT, **getattr(E, "HELD_OUT", {})}


def main():
    ap = argparse.ArgumentParser()
    for k, v in dict(out="runs/pk/x", mode="paired", iters=500, seed=1, B=64, N=8, Z=8, lr=3e-4, dlr=3e-4, ent=0.01, dent=0.01,
                     threads=1, eval_every=25, ckevery=50, buf=1000, replay=0.8, beta=0.3, stale=0.3, edits=2, score="pvl", reps=4, sfl_T=50, sfl_N=2000, sfl_K=200, rho=0.5, pmode="progress", env="pk_env", fixed="", init="", init_role="prot", feat_only=-1, bc=0.0).items():
        ap.add_argument("--" + k, type=type(v), default=v)
    A = ap.parse_args(); PMODE[0] = A.pmode; set_env(A.env)
    torch.manual_seed(A.seed); np.random.seed(A.seed); torch.set_num_threads(A.threads)
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    nd = A.N * E.DES_SLOT + A.N + A.Z
    prot, anta, des = Agent(E.OBS_RUNNER, len(E.ACTIONS)), Agent(E.OBS_RUNNER, len(E.ACTIONS)), Agent(nd, len(E.CHOICES))
    if A.init:   # start the runner from a trained checkpoint (e.g. a PAIRED protagonist or antagonist)
        prot.load_state_dict(torch.load(A.init, weights_only=False)[A.init_role])
    op, oa, od = (torch.optim.Adam(x.parameters(), lr=l) for x, l in ((prot, A.lr), (anta, A.lr), (des, A.dlr)))
    held = {k: [idx(c) for c in v] for k, v in held_out().items()}
    f = open(out / "log.csv", "w", newline=""); wr = csv.writer(f)
    wr.writerow(["iter", "courses", "prot_finish", "anta_finish", "maker_win", "neither", "prot_platforms", "regret", "mean_dz", "mean_absdx", "frac_up",
                 "max_dz_up", "ent_prot", "ent_des", "sec"])
    fe = open(out / "eval.csv", "w", newline=""); we = csv.writer(fe); we.writerow(["iter"] + list(held))
    t0 = time.time(); courses_seen = 0
    for it in range(A.iters):
        # 1. courses
        z = np.random.randn(A.B, A.Z).astype(np.float32)
        chosen = -np.ones((A.B, A.N), int); DO, DA, DLP, DV = [], [], [], []
        for s in range(A.N):
            if A.mode in ("dr", "accel", "sfl"):
                pool = np.arange(len(E.CHOICES)) if A.feat_only < 0 else np.array([i for i, c in enumerate(E.CHOICES) if c[3] == A.feat_only])
                chosen[:, s] = np.random.choice(pool, size=A.B); continue
            o = torch.tensor(E.designer_obs(chosen, s, A.N, z))
            with torch.no_grad():
                d = torch.distributions.Categorical(logits=des.pi(o)); a = d.sample(); v = des.v(o).squeeze(1)
            chosen[:, s] = a.numpy(); DO.append(o); DA.append(a); DLP.append(d.log_prob(a)); DV.append(v)
        courses = [list(c) for c in chosen]; courses_seen += A.B
        if A.fixed:   # diagnostic: train on one hand-made course only (can the runner learn it at all?)
            courses = [list(held[A.fixed]) for _ in range(A.B)]
        if A.mode == "sfl":   # SFL (Rutherford et al. 2024, Alg. 1-2): every sfl_T iters keep the top-K learnability courses of sfl_N random ones; batch = rho buffer + rest random
            if it % A.sfl_T == 0:
                pool = [list(np.random.randint(len(E.CHOICES), size=A.N)) for _ in range(A.sfl_N)]
                ls = np.concatenate([level_score(prot, pool[i:i + 256], A.reps, A.N) for i in range(0, A.sfl_N, 256)])
                sbuf = [pool[i] for i in np.argsort(-ls)[:A.sfl_K]]; sfl_ls = float(np.sort(ls)[-A.sfl_K:].mean())
            nb = int(A.rho * A.B); pick = np.random.randint(len(sbuf), size=nb)
            courses = [list(sbuf[i]) for i in pick] + courses[nb:]
        if A.mode == "accel":   # ACCEL (Parker-Holder et al. 2022): replay high-regret courses from a buffer, edit them, keep edits with high regret
            if it == 0: buf, score, seen = [], [], []
            if len(buf) >= A.B and np.random.rand() < A.replay:
                rank = np.empty(len(buf)); rank[np.argsort(-np.array(score))] = np.arange(1, len(buf) + 1)
                ps = rank ** (-1 / A.beta); ps /= ps.sum(); st = it - np.array(seen, float); pst = st / st.sum() if st.sum() > 0 else np.full(len(buf), 1 / len(buf))
                pick = np.random.choice(len(buf), A.B, replace=False, p=(1 - A.stale) * ps + A.stale * pst)
                courses = [list(buf[i]) for i in pick]
                pdata, PR = run_runner(prot, courses); ep = ppo(prot, op, *pdata, ent=A.ent)
                new = PR.pvl if A.score == "pvl" else level_score(prot, courses, A.reps, A.N)
                for j, i in enumerate(pick): score[i] = float(new[j]); seen[i] = it
                cand = []
                for c in courses:   # edits: change A.edits random platforms of the replayed course
                    c = list(c)
                    for _ in range(A.edits): c[np.random.randint(A.N)] = np.random.randint(len(E.CHOICES))
                    cand.append(c)
            else:
                cand, PR, ep = courses, None, float("nan")
            _, CR = run_runner(prot, cand)   # evaluate new / edited courses without training on them
            cs = CR.pvl if A.score == "pvl" else level_score(prot, cand, A.reps, A.N)
            for j, c in enumerate(cand):
                if len(buf) < A.buf: buf.append(c); score.append(float(cs[j])); seen.append(it)
                else:
                    lo = int(np.argmin(score))
                    if cs[j] > score[lo]: buf[lo] = c; score[lo] = float(cs[j]); seen[lo] = it
            if PR is None: PR = CR; courses = cand
        # 2. runs
        if A.mode != "accel":
            pdata, PR = run_runner(prot, courses)
            ep = ppo(prot, op, *pdata, ent=A.ent)
        regret = np.zeros(A.B); afin = np.zeros(A.B, bool)
        if A.mode == "paired":
            adata, AR = run_runner(anta, courses)
            ppo(anta, oa, *adata, ent=A.ent)
            if A.bc > 0:   # "watch the maker's runner": the challenger imitates the antagonist on courses only the antagonist finished
                teach = (AR.best == A.N) & (PR.best < A.N); sel = torch.tensor(teach[AR.cidx])
                if sel.any():
                    BO, BA = adata[0][sel], adata[1][sel]
                    for _ in range(2):
                        for i in torch.randperm(len(BA)).chunk(4):
                            l = -A.bc * torch.distributions.Categorical(logits=prot.pi(BO[i])).log_prob(BA[i]).mean()
                            op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(prot.parameters(), 0.5); op.step()
            regret = np.maximum(0.0, AR.ret - PR.ret); afin = AR.best == A.N
            # 3. designer: terminal reward = regret, no discount over its 8 choices
            Rg = torch.tensor(regret, dtype=torch.float32)
            DV_ = torch.stack(DV); adv = (Rg.unsqueeze(0) - DV_).flatten(); ret = Rg.repeat(A.N)
            ed = ppo(des, od, torch.cat(DO), torch.cat(DA), torch.cat(DLP), adv, ret, ent=A.dent)
        else:
            ed = float("nan")
        pfin = PR.best == A.N
        dz = np.array([[E.CHOICES[c][0] for c in cc] for cc in courses]); dx = np.array([[E.CHOICES[c][1] for c in cc] for cc in courses]); dy = np.array([[E.CHOICES[c][2] for c in cc] for cc in courses])
        up = dy == 1
        wr.writerow([it, courses_seen, round(pfin.mean(), 3), round(afin.mean(), 3), round((afin & ~pfin).mean(), 3), round((~afin & ~pfin).mean(), 3),
                     round(PR.best.mean(), 2), round(regret.mean(), 4), round(dz.mean(), 2), round(np.abs(dx).mean(), 2), round(up.mean(), 3),
                     int(dz[up].max()) if up.any() else 0, round(ep, 3), round(ed, 3) if ed == ed else "", round(time.time() - t0)]); f.flush()
        if it % A.eval_every == 0 or it == A.iters - 1:
            row = [it]
            for k, c in held.items():
                _, R = run_runner(prot, [c] * 16)
                row.append(round(float((R.best == A.N).mean()), 3))
            we.writerow(row); fe.flush()
            print(f"it {it} prot_fin {pfin.mean():.2f} anta_fin {afin.mean():.2f} regret {regret.mean():.3f} dz {dz.mean():.2f} up {up.mean():.2f} held {row[1:]} {time.time()-t0:.0f}s", flush=True)
        if it % A.ckevery == 0 or it == A.iters - 1:
            (out / "ckpt").mkdir(exist_ok=True)
            torch.save(dict(prot=prot.state_dict(), anta=anta.state_dict(), des=des.state_dict(), args=vars(A)), out / "ckpt" / f"it{it:04d}.pt")
            if A.mode == "accel":   # what the level buffer holds (for checking what ACCEL selects)
                import json; json.dump(dict(courses=[[int(x) for x in c] for c in buf], score=score, seen=seen), open(out / "ckpt" / f"buf{it:04d}.json", "w"))


if __name__ == "__main__":
    main()
