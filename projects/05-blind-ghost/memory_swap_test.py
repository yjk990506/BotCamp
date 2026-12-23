"""Intervention test of the learned signal code: when the blind bot receives the 'sideways' colour, swap the PREVIOUS colour in its memory
(a <-> b) and see whether the side it picks flips. Usage: python memory_swap_test.py <model> --side 5 --a 1 --b 4 [--steps 3000]
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from train import Field, mlp
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--side", type=int); ap.add_argument("--a", type=int); ap.add_argument("--b", type=int)
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--pad", type=int, default=1); x = ap.parse_args()
ck = torch.load(x.ckpt, map_location="cpu", weights_only=False); A = ck["args"]; torch.manual_seed(0)
env = Field(512, A["W"], A["L"], A["T"], A["K"], A["dens"], 0, 5, A.get("mine", 0.3), A.get("prog", 0.0), A.get("hist", 2), A.get("acts", 0), A.get("ego", 0), A.get("view", 3), 0, A.get("pad", 0) or x.pad, A.get("edge", 0))
bo, go = env.obs(); blind, ghost = mlp(bo.shape[1], 5), mlp(go.shape[1], A["K"] + 1); blind.load_state_dict(ck["blind"]); ghost.load_state_dict(ck["ghost"])
assert A.get("delay", 1) == 0
R = {x.a: [], x.b: []}   # prev colour -> list of (P(x-1), P(x+1)) original, swapped
for _ in range(x.steps):
    bo, go = env.obs()
    with torch.no_grad():
        lg = ghost(torch.tensor(go)); lg[:, 0] = -1e9 if A.get("nonull", 0) else lg[:, 0]; ag = torch.distributions.Categorical(logits=lg).sample().numpy()
        old = env.tok.copy(); env.tok[:, 1:] = env.tok[:, :-1].copy(); env.tok[:, 0] = ag
        bo, _ = env.obs(); p0 = torch.softmax(blind(torch.tensor(bo)), 1).numpy()
        sel = (env.tok[:, 0] == x.side) & np.isin(env.tok[:, 1], [x.a, x.b])
        if sel.any():
            prev = env.tok[:, 1].copy(); t2 = env.tok.copy(); t2[sel, 1] = np.where(prev[sel] == x.a, x.b, x.a); env.tok = t2
            bo2, _ = env.obs(); p1 = torch.softmax(blind(torch.tensor(bo2)), 1).numpy()
            for i in np.where(sel)[0]: R[int(prev[i])].append((p0[i, 3], p0[i, 4], p1[i, 3], p1[i, 4]))
        env.tok = old
        ab = torch.distributions.Categorical(logits=torch.log(torch.tensor(p0) + 1e-9)).sample().numpy()
    env.step(ab, ag)
for k, v in R.items():
    v = np.array(v); o = k; s = x.b if k == x.a else x.a
    print(f"prev colour {o} (n={len(v)}): P(x-1) {v[:,0].mean():.2f}  P(x+1) {v[:,1].mean():.2f}   | memory changed to {s}: P(x-1) {v[:,2].mean():.2f}  P(x+1) {v[:,3].mean():.2f}")
