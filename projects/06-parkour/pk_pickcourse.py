"""Pick a MAKER course for the practice time-lapse: hard at round 0, mostly finished at round 400 (simulator, 32 runs per checkpoint)."""
import os, sys, numpy as np, torch
os.environ.setdefault("PK_NO_WALL", "1")
import pk_train as T
E = T.set_env("pk_env2")
from pk_train import Agent, run_runner
from pk_eval import designer_courses
torch.set_num_threads(4)
P = "runs/pk6/pairedH_s1/ckpt/"
def ag(it):
    d = torch.load(P + f"it{it:04d}.pt", weights_only=False); a = Agent(E.OBS_RUNNER, len(E.ACTIONS)); a.load_state_dict(d["prot"]); return a, d
r400, d = ag(400); A = d["args"]
des = Agent(A["N"] * E.DES_SLOT + A["N"] + A["Z"], len(E.CHOICES)); des.load_state_dict(d["des"])
cs = designer_courses(des, A, 40, seed=13)
rs = {it: ag(it)[0] for it in (0, 100, 200, 300, 400)}
for k, c in enumerate(cs):
    f = {it: float(np.mean(run_runner(r, [c] * 32)[1].best == 8)) for it, r in rs.items()}
    pl = {it: float(np.mean(run_runner(r, [c] * 32)[1].best)) for it, r in rs.items()}
    if f[400] >= 0.6: print(k, [E.CHOICES[x] for x in c], "finish", f, "platforms", {i: round(v, 1) for i, v in pl.items()}, flush=True)
