"""Evaluate course-maker vs runner checkpoints.
For each run: protagonist finish rate on every held-out course (64 runs each, actions sampled as in training), on 512 random
courses, and on 512 courses from every PAIRED designer given with --designers; plus 12 sample courses from its own designer.
Usage: python pk_eval.py runs/pk/dr_s1 runs/pk/paired_s1 ... [--designers runs/pk/paired_s1 runs/pk/paired_s2]
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import os, importlib
import pk_train as T
E = T.set_env(os.environ.get("PK_ENV", "pk_env"))
from pk_train import Agent, idx, run_runner
HELD_OUT = T.held_out()


def load(run):
    ck = sorted((Path(run) / "ckpt").glob("it*.pt"))[-1]
    d = torch.load(ck, weights_only=False); a = d["args"]
    prot, des = Agent(E.OBS_RUNNER, len(E.ACTIONS)), Agent(a["N"] * E.DES_SLOT + a["N"] + a["Z"], len(E.CHOICES))
    prot.load_state_dict(d["prot"]); des.load_state_dict(d["des"])
    return prot, des, a, ck.name


def designer_courses(des, a, n, seed=0):
    rng = np.random.default_rng(seed); z = rng.standard_normal((n, a["Z"])).astype(np.float32)
    chosen = -np.ones((n, a["N"]), int)
    for s in range(a["N"]):
        with torch.no_grad():
            chosen[:, s] = torch.distributions.Categorical(logits=des.pi(torch.tensor(E.designer_obs(chosen, s, a["N"], z)))).sample().numpy()
    return [list(c) for c in chosen]


def finish(prot, courses, N=8, chunk=128):
    f = []
    for i in range(0, len(courses), chunk):
        _, R = run_runner(prot, courses[i:i + chunk]); f += list(R.best == N)
    return float(np.mean(f))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--designers", nargs="*", default=[]); ap.add_argument("--out", default="")
    A = ap.parse_args(); torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(1)   # many evals run side by side on the VM
    rnd = [list(np.random.randint(len(E.CHOICES), size=8)) for _ in range(512)]
    des_courses = {}
    for d in A.designers:
        _, des, a, _ = load(d); des_courses[Path(d).name] = designer_courses(des, a, 512)
    res = {}
    for run in A.runs:
        prot, des, a, ck = load(run); name = Path(run).name; r = {"ckpt": ck}
        for k, v in HELD_OUT.items(): r[k] = finish(prot, [[idx(c) for c in v]] * 64)
        r["held_out_mean"] = float(np.mean([r[k] for k in HELD_OUT]))
        r["random_512"] = finish(prot, rnd)
        for k, cs in des_courses.items(): r["designer_" + k] = finish(prot, cs)
        if a["mode"] == "paired" and hasattr(E, "build"):
            cs = designer_courses(des, a, 512, seed=2); fe = {1: 0, 2: 0, 3: 0}
            for c in cs:
                for f, _ in E.build(c, with_feats=True)[2]: fe[f] += 1
            r["designer_obstacles_per_course"] = {k: v / len(cs) for k, v in fe.items()}
            r["designer_own_finish"] = finish(prot, cs)
        if a["mode"] == "paired":
            r["sample_courses"] = [[E.CHOICES[c] for c in cc] for cc in designer_courses(des, a, 12, seed=1)]
        res[name] = r
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "sample_courses"}, flush=True)
    if A.out: json.dump(res, open(A.out, "w"), indent=1)


if __name__ == "__main__":
    main()
