"""Look inside a trained minefield pair: outcomes, what each signal makes the blind bot do, and what happens when the signals are cut.
Usage: python eval.py models/round0300.pt [--games 4000]
"""
import argparse, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train import Field, mlp

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--games", type=int, default=4000); ap.add_argument("--ghost_from", default=""); ap.add_argument("--pad", type=int, default=0); ap.add_argument("--dens", type=float, default=-1); a = ap.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); A = ck["args"]
GK = torch.load(a.ghost_from, map_location="cpu", weights_only=False)["ghost"] if a.ghost_from else ck["ghost"]   # swap test: this team's blind bot with another team's ghost
if a.dens >= 0: A["dens"] = a.dens
MOVES = ["stay", "forward", "back", "left", "right"]


def run(mute_test):
    env = Field(512, A["W"], A["L"], A["T"], A["K"], A["dens"], A["mute"] or mute_test, 99, A.get("mine", 0.3), A.get("prog", 0.0), A.get("hist", 2), A.get("acts", 0), A.get("ego", 0), A.get("view", 3), 0, A.get("pad", 0) or a.pad, A.get("edge", 0))
    bo, go = env.obs(); blind, ghost = mlp(bo.shape[1], 5), mlp(go.shape[1], A["K"] + 1)
    blind.load_state_dict(ck["blind"]); ghost.load_state_dict(GK)
    pair = np.zeros((A["K"] + 1, 5)); spk = np.zeros((5, A["K"] + 1)); G = W = Bm = 0; rows = []; still = moves = 0
    # count only the first kk episodes of every env: counting the first N finished episodes over-samples fast (winning) games
    kk = -(-a.games // env.E); cnt = np.zeros(env.E, int)
    while (cnt < kk).any():
        bo, go = env.obs()
        with torch.no_grad():
            ag = torch.distributions.Categorical(logits=ghost(torch.tensor(go)) - (1e9 if A.get("nonull", 0) else 0) * torch.nn.functional.one_hot(torch.zeros(len(go), dtype=torch.long), A["K"] + 1)).sample().numpy()
            if A.get("delay", 1) == 0 and not (A["mute"] or mute_test):
                old = env.tok.copy(); env.tok[:, 1:] = env.tok[:, :-1].copy(); env.tok[:, 0] = ag; bo, _ = env.obs(); env.tok = old
            ab = torch.distributions.Categorical(logits=blind(torch.tensor(bo))).sample().numpy()
        seen = ag.copy() if A.get("delay", 1) == 0 else env.tok[:, 0].copy(); best = env.best.copy()
        np.add.at(spk, (env.nxt[np.arange(env.E), env.z + 1, env.x], ag), 1)
        live = cnt < kk
        r, d, info = env.step(ab, ag)
        np.add.at(pair, (seen[live], ab[live]), 1); still += (ab[live] == 0).sum(); moves += live.sum()
        dn = info["done"] & live
        G += dn.sum(); W += (info["win"] & live).sum(); Bm += (info["boom"] & live).sum(); rows += list(np.where(info["win"], A["L"], best)[dn]); cnt += info["done"]
    return dict(win=W / G, mines=Bm / G, row=float(np.mean(rows)), still=still / moves, pair=pair, spk=spk)


for label, m in [("as trained", 0), ("signals cut at test", 1)]:
    R = run(m)
    print(f"{label:22s} win {R['win']:.3f}  mines/game {R['mines']:.2f}  furthest row {R['row']:.1f}/{A['L']}  share of 'stay' moves {R['still']:.2f}")
    if m == 0 and not A["mute"]:
        p = R["pair"] / R["pair"].sum(1, keepdims=True)
        Rg = R["pair"]; print("  what the blind bot does after each signal (row = signal received, % of moves):")
        print("  " + " " * 10 + "".join(f"{x:>9s}" for x in MOVES) + "   share of steps")
        for k in range(A["K"] + 1):
            print(f"  {'none' if k == 0 else 'colour ' + str(k):10s}" + "".join(f"{100 * v:9.0f}" for v in p[k]) + f"   {R['pair'][k].sum() / R['pair'].sum():.2f}")
        q = R["spk"][1:] / np.maximum(R["spk"][1:].sum(1, keepdims=True), 1)
        print("  what the ghost sends when the safe next move is ... (% of steps):")
        print("  " + " " * 10 + "".join(f"{('none' if k == 0 else 'colour ' + str(k)):>10s}" for k in range(A["K"] + 1)))
        for i, mv in enumerate(["forward", "back", "left", "right"]):
            print(f"  {mv:10s}" + "".join(f"{100 * v:10.0f}" for v in q[i]) + f"   (n={int(R['spk'][1 + i].sum())})")
