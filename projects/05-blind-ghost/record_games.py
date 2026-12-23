"""Record whole games of a trained minefield pair (for filming replays): field, and per step the blind bot's cell, the signal it got, its move, mine / win.
Usage: python record_games.py <model> --out games.json [--games 40] [--cut 1] [--ghost_from other.pt] [--dens 0.5] [--seed 7]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train import Field, mlp

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--out", required=True); ap.add_argument("--games", type=int, default=40)
ap.add_argument("--cut", type=int, default=0); ap.add_argument("--ghost_from", default=""); ap.add_argument("--pad", type=int, default=0); ap.add_argument("--dens", type=float, default=0.5); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--tamper", default="")   # "side,a,b": when the side colour arrives after a or b, swap that previous colour in the blind's memory (first time per game)
a = ap.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); A = ck["args"]
GK = torch.load(a.ghost_from, map_location="cpu", weights_only=False)["ghost"] if a.ghost_from else ck["ghost"]
torch.manual_seed(a.seed)
env = Field(1, A["W"], A["L"], A["T"], A["K"], a.dens, A["mute"] or a.cut, a.seed, A.get("mine", 0.3), A.get("prog", 0.0), A.get("hist", 2), A.get("acts", 0), A.get("ego", 0), A.get("view", 3), 0, A.get("pad", 0) or a.pad, A.get("edge", 0))
bo, go = env.obs(); blind, ghost = mlp(bo.shape[1], 5), mlp(go.shape[1], A["K"] + 1); blind.load_state_dict(ck["blind"]); ghost.load_state_dict(GK)
games = []; cur = None
while len(games) < a.games:
    if cur is None: cur = dict(mines=env.mines[0].astype(int).tolist(), steps=[], start=[int(env.x[0]), int(env.z[0])])
    bo, go = env.obs()
    with torch.no_grad():
        ag = torch.distributions.Categorical(logits=ghost(torch.tensor(go)) - (1e9 if A.get("nonull", 0) else 0) * torch.nn.functional.one_hot(torch.zeros(len(go), dtype=torch.long), A["K"] + 1)).sample().numpy()
        tampered = False
        if A.get("delay", 1) == 0 and not (A["mute"] or a.cut):
            old = env.tok.copy(); env.tok[:, 1:] = env.tok[:, :-1].copy(); env.tok[:, 0] = ag
            if a.tamper and cur is not None and not cur.get("tampered"):
                sc, ta, tb = map(int, a.tamper.split(","))
                if env.tok[0, 0] == sc and env.tok[0, 1] in (ta, tb):
                    cur["tampered"] = True; tampered = int(env.tok[0, 1]); env.tok[0, 1] = tb if env.tok[0, 1] == ta else ta
            bo, _ = env.obs(); env.tok = old
        ab = torch.distributions.Categorical(logits=blind(torch.tensor(bo))).sample().numpy()
    seen = int(ag[0]) if A.get("delay", 1) == 0 else int(env.tok[0, 0])
    if A["mute"] or a.cut: seen = 0
    sent = int(ag[0]); safe = int(env.nxt[0, env.z[0] + 1, env.x[0]])
    r, d, info = env.step(ab, ag)
    # cell the move led to (before the reset to the start on a mine)
    dx = [0, 0, 0, -1, 1][int(ab[0])]; dz = [0, 1, -1, 0, 0][int(ab[0])]; px, pz = cur["steps"][-1]["to"] if cur["steps"] else cur["start"]
    to = [int(np.clip(px + dx, 0, A["W"] - 1)), int(np.clip(pz + dz, -1, A["L"]))]
    cur["steps"].append(dict(sent=sent, seen=seen, move=int(ab[0]), safe=safe, to=to, boom=bool(info["boom"][0]), win=bool(info["win"][0]), tamper=tampered))
    if info["boom"][0]: cur["steps"][-1]["to"] = to; cur["steps"].append(dict(sent=0, seen=0, move=-1, safe=0, to=[A["W"] // 2, -1], boom=False, win=False, reset=True))
    if info["done"][0]: cur["win"] = bool(info["win"][0]); games.append(cur); cur = None
json.dump(dict(args={k: A[k] for k in ("W", "L", "K")}, dens=a.dens, games=games), open(a.out, "w"))
w = [g["win"] for g in games]; b = [sum(s["boom"] for s in g["steps"]) for g in games]
print(f"{len(games)} games  win {np.mean(w):.2f}  mines/game {np.mean(b):.2f}  steps {np.mean([len(g['steps']) for g in games]):.1f}")
