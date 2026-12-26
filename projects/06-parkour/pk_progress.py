"""Training progress of a PAIRED run from its checkpoints (for the video graphs and scene picking).
Per checkpoint: protagonist and antagonist finish rate on 64 courses of that checkpoint's designer, maker-team win share,
protagonist held-out mean, designer course stats (mean forward gap, share of up-steps, distinct courses in 64).
usage: python pk_progress.py runs/pk/pairedH_s1 out.csv"""
import sys, csv
from pathlib import Path
import numpy as np, torch
import os
import pk_train as T
E = T.set_env(os.environ.get("PK_ENV", "pk_env"))
from pk_train import Agent, idx, run_runner
from pk_eval import designer_courses
HELD_OUT = T.held_out()
STEP = int(os.environ.get("PK_STEP", "1"))
torch.set_num_threads(1)
run, out = Path(sys.argv[1]), sys.argv[2]
rows = []


def obstacle_counts(cs):
    fe = {1: 0, 2: 0, 3: 0}
    for c in cs:
        for f, _ in E.build(c, with_feats=True)[2]: fe[f] += 1
    return {k: v / len(cs) for k, v in fe.items()}

for ck in sorted((run / "ckpt").glob("it*.pt"))[::STEP]:
    d = torch.load(ck, weights_only=False); a = d["args"]
    prot, anta = Agent(E.OBS_RUNNER, len(E.ACTIONS)), Agent(E.OBS_RUNNER, len(E.ACTIONS))
    des = Agent(a["N"] * E.DES_SLOT + a["N"] + a["Z"], len(E.CHOICES))
    prot.load_state_dict(d["prot"]); anta.load_state_dict(d["anta"]); des.load_state_dict(d["des"])
    cs = designer_courses(des, a, 64, seed=3)
    _, P = run_runner(prot, cs); _, A = run_runner(anta, cs)
    pf, af = P.best == a["N"], A.best == a["N"]
    held = np.mean([np.mean(run_runner(prot, [[idx(c) for c in v]] * 32)[1].best == a["N"]) for v in HELD_OUT.values()])
    ch = np.array([[E.CHOICES[c] for c in cc] for cc in cs])
    rows.append(dict(it=int(ck.stem[2:]), prot_fin=pf.mean(), anta_fin=af.mean(), maker_win=(af & ~pf).mean(), runner_win=(pf & ~af).mean(),
                     held=held, dz=ch[..., 0].mean(), up=(ch[..., 2] == 1).mean(), down=(ch[..., 2] == -1).mean(), absdx=np.abs(ch[..., 1]).mean(),
                     distinct=len({tuple(c) for c in cs}),
                     **({f"obst{k}": v for k, v in obstacle_counts(cs).items()} if hasattr(E, "build") else {}),
                     **{"held_" + k: float(np.mean(run_runner(prot, [[idx(c) for c in v]] * 32)[1].best == a["N"])) for k, v in HELD_OUT.items()}))
    print(rows[-1], flush=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
