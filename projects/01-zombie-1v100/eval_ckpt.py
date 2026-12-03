"""Evaluate checkpoints on the training server (no client): N full episodes each, same rules as training (basic kit, 100 zombies,
600 s limit). Prints kills, clear rate, death rate, mean clear time. Usage: python eval_ckpt.py <ckpt.pt>... [--eps 32] [--greedy]"""
import argparse, time
import numpy as np, torch
from train import Policy
from games.mczombie import Mczombie
ap = argparse.ArgumentParser(); ap.add_argument("ckpts", nargs="+"); ap.add_argument("--eps", type=int, default=32); ap.add_argument("--greedy", action="store_true"); ap.add_argument("--speed", type=float, default=10)
a = ap.parse_args()
env = Mczombie(n_env=8, speed=a.speed, total=100, steps=6000, wave=100, kit="basic", rew="fight", extra_env={"Z_PREFIX": "ze"})
for c in a.ckpts:
    pol = Policy(env.OBS, n_actions=env.N_ACTIONS); pol.load_state_dict(torch.load(c)); pol.eval()
    env.ep_log.clear(); t0 = time.time(); skip = 8 if c != a.ckpts[0] else 0   # episodes already running under the previous checkpoint
    while len(env.ep_log) < a.eps + skip:
        with torch.no_grad():
            lg, _ = pol(torch.from_numpy(env.observe()))
            act = lg.argmax(-1) if a.greedy else torch.distributions.Categorical(logits=lg).sample()
        env.step(act.numpy())
    E = np.array(env.ep_log[skip:skip + a.eps], dtype=float); cl = E[:, 3] == 1
    print(f"{c}: eps {len(E)} kills {E[:,0].mean():.1f} clear {cl.mean():.0%} died {E[:,2].mean():.0%} clear_time {E[cl,1].mean()/10 if cl.any() else 0:.0f}s life {E[:,1].mean()/10:.0f}s ({time.time()-t0:.0f}s)", flush=True)
env.close()
