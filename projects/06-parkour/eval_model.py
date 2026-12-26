"""Evaluate one saved model file on the 10 hand-made exam courses (64 runs each, actions sampled as in training).
usage: python eval_model.py models/maker_runner_tester_round1999.pt [--role prot|anta]
  prot = RUNNER (the challenger; also SOLO in solo_round1999.pt), anta = TESTER (MAKER's teammate)"""
import os, sys, argparse
os.environ.setdefault("PK_ENV", "pk_env2"); os.environ.setdefault("PK_NO_WALL", "1")
import numpy as np, torch
import pk_train as T
E = T.set_env("pk_env2")
from pk_train import Agent, idx, run_runner

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--role", default="prot"); ap.add_argument("--runs", type=int, default=64)
A = ap.parse_args(); torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(1)
ag = Agent(E.OBS_RUNNER, len(E.ACTIONS)); ag.load_state_dict(torch.load(A.model, weights_only=False)[A.role])
res = {}
for k, v in T.held_out().items():
    res[k] = float(np.mean(run_runner(ag, [[idx(c) for c in v]] * A.runs)[1].best == 8))
    print(f"{k:22s} {res[k]:.3f}", flush=True)
print(f"{'mean':22s} {np.mean(list(res.values())):.3f}")
