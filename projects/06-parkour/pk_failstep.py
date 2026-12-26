"""Where do the runners fall on a designer's courses? For each failed run, the step (dz, dx, dy, feature) the runner was attempting.
usage: PK_NO_WALL=1 python pk_failstep.py <ckpt> [n]"""
import sys, os, collections, numpy as np, torch
os.environ.setdefault("PK_ENV", "pk_env2")
import pk_train as T
E = T.set_env("pk_env2")
from pk_train import Agent, run_runner
from pk_eval import designer_courses
torch.set_num_threads(2)
d = torch.load(sys.argv[1], weights_only=False); a = d["args"]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
des = Agent(a["N"] * E.DES_SLOT + a["N"] + a["Z"], len(E.CHOICES)); des.load_state_dict(d["des"])
cs = designer_courses(des, a, n, seed=21)
FN = {0: "plain", 2: "ceiling over landing", 3: "head-hitter take-off"}
for role in ("prot", "anta"):
    ag = Agent(E.OBS_RUNNER, len(E.ACTIONS)); ag.load_state_dict(d[role])
    att, fail = collections.Counter(), collections.Counter()
    _, R = run_runner(ag, cs)
    for c, b in zip(cs, R.best):
        for i in range(min(int(b) + 1, a["N"])):
            dz, dx, dy, f = E.CHOICES[c[i]]; k = (FN[f], f"dz{dz}", f"dy{dy:+d}")
            att[k] += 1
            if i == b: fail[k] += 1
    print(role, "finish", round(float(np.mean(R.best == a["N"])), 3))
    by = lambda key: {v: (sum(fail[k] for k in att if key(k) == v), sum(att[k] for k in att if key(k) == v)) for v in sorted({key(k) for k in att})}
    for name, key in (("feature", lambda k: k[0]), ("gap", lambda k: k[1]), ("height", lambda k: k[2])):
        print(" ", name, {v: f"{f}/{t} fail {f / max(t, 1):.0%}" for v, (f, t) in by(key).items()})
