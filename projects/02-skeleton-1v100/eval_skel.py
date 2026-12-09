"""Evaluate saved GRU models (1 bot vs 100 skeletons, sword kit, 600 s limit) without the client, to compare
recording conditions with training. Usage: python eval_skel.py <ckpt>... [--eps 24] [--envs 8] [--pretty] [--time 5000] [--port 25566]
Prints per checkpoint: episodes, mean/median seconds survived, own kills, all skeleton deaths, clear rate."""
import argparse, time
import numpy as np, torch
from train_rmappo import RecNet, flat_action
from games.mcskel import Mcskel, N_MOVE, N_JUMP, N_TURN
ap = argparse.ArgumentParser(); ap.add_argument("ckpts", nargs="+"); ap.add_argument("--eps", type=int, default=24); ap.add_argument("--envs", type=int, default=8)
ap.add_argument("--pretty", action="store_true"); ap.add_argument("--time", default=""); ap.add_argument("--port", type=int, default=25566); ap.add_argument("--per_arena", type=int, default=0, help="unbiased: every arena plays exactly this many fresh episodes (first-N-to-finish drops long games)"); ap.add_argument("--two", action="store_true", help="both servers 25565+25566, as in training")
a = ap.parse_args()
ex = {"Z_SPAWN_FIX": "1", "Z_PREFIX": "ev"}
if a.pretty: ex.update({"Z_PRETTY": "1", "Z_THEME": "desert"})
if a.time: ex["Z_TIME"] = a.time
env = Mcskel(n_env=a.envs, speed=1, total=100, steps=6000, kit="sword", rew="skel2", servers=[[25565, 25575], [25566, 25576]] if a.two else [[a.port, a.port + 10]], workers=6 if a.two else 1, extra_env=ex)
sizes = [N_MOVE, N_JUMP, N_TURN, env.n_use]; E = a.envs
for c in a.ckpts:
    pol = RecNet(env.OBS, sizes, 128); pol.load_state_dict(torch.load(c)["actor"]); pol.eval()
    h = torch.zeros(E, 128); prev = np.zeros(E); env.ep_log.clear(); t0 = time.time(); fresh = np.ones(E, bool)   # count only episodes started under this ckpt
    eps = []; cnt = np.zeros(E, int); want = a.per_arena
    while (len(eps) < a.eps) if not want else (cnt.min() < want):
        o = env.observe().reshape(E, -1); alive = (np.abs(o).sum(1) > 0).astype(float)
        s0 = torch.tensor(((alive > 0) & (prev == 0)).astype(np.float32))
        with torch.no_grad():
            lg, h = pol.step(torch.from_numpy(o), h, s0)
            parts = torch.stack([torch.distributions.Categorical(logits=l).sample() for l in lg], -1)
        n0 = len(env.ep_log)
        r, d, v, _ = env.step(flat_action(parts.numpy(), sizes).reshape(E, 1))
        prev = v[:, 0] * (1 - d[:, 0])
        new, di = env.ep_log[n0:], np.flatnonzero(d[:, 0])
        assert len(new) == len(di), (len(new), di)
        for i, row in zip(di, new):
            if not fresh[i] and (not want or cnt[i] < want): eps.append(row); cnt[i] += 1
            fresh[i] = False
    R = np.array(eps if want else eps[:a.eps], float)
    print(f"{c} pretty={a.pretty} time={a.time or 'noon'} envs={E} two={a.two}: eps {len(R)} life mean {R[:,1].mean()/10:.1f}s median {np.median(R[:,1])/10:.1f}s "
          f"own {R[:,5].mean():.2f} all {R[:,0].mean():.1f} clear {R[:,3].mean():.0%} p90 {np.percentile(R[:,1],90)/10:.0f}s max {R[:,1].max()/10:.0f}s timeouts {((R[:,2]==0)&(R[:,3]==0)).mean():.0%} sync {env.sync:.2f} ({time.time()-t0:.0f}s)", flush=True)
env.close()
