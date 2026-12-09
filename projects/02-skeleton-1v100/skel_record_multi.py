"""Record many 1-vs-100-skeleton games at once for video: K arenas side by side on the demo server, one Flashback client
watching all of them from above (recording/replay_multi.sh). Every finished game is written as its own episode log
watch/replay/<session>_a<arena>_e<k>.json (same format as skel_record.py, plus "arena" and "centre_x"), so replay_cam.py can point the
export camera at that arena later. Bots are Bot01..BotK, all with the same skin (set by the caller).
Usage: python skel_record_multi.py <ckpt.pt> <session> <minutes> [--envs 6]"""
import argparse, json, os, time
import numpy as np, torch
from train_rmappo import RecNet, flat_action
from games.mcskel import Mcskel, N_MOVE, N_JUMP, N_TURN
ap = argparse.ArgumentParser(); ap.add_argument("policy"); ap.add_argument("session"); ap.add_argument("minutes", type=float)
ap.add_argument("--envs", type=int, default=6); ap.add_argument("--time", default="5000"); ap.add_argument("--theme", default="desert")
a = ap.parse_args(); E = a.envs
names = ",".join(f"Bot{i + 1:02d}" for i in range(E))
env = Mcskel(n_env=E, speed=1, total=100, steps=6000, kit="sword", rew="skel2",
             extra_env={"MC_PORT": "25566", "RCON_PORT": "25576", "Z_RECORD": "1", "Z_PRETTY": "1", "Z_SPAWN_FIX": "1",
                        "Z_TIME": a.time, "Z_THEME": a.theme, "Z_NAMES": names})
sizes = [N_MOVE, N_JUMP, N_TURN, env.n_use]
torch.manual_seed(int(time.time())); pol = RecNet(env.OBS, sizes, 128)
if a.policy != "random": pol.load_state_dict(torch.load(a.policy)["actor"])
pol.eval()
h = torch.zeros(E, 128); prev = np.zeros(E)
buf = [[] for _ in range(E)]; tw = [[] for _ in range(E)]; ne = [0] * E; t0 = time.time(); out = []
R = os.path.join(os.environ["BOTCAMP_WORK"], "lab/watch/replay")   # workspace folder (lab/, mc/ inside), as in recording/
while time.time() - t0 < a.minutes * 60:
    o = env.observe().reshape(E, -1); alive = (np.abs(o).sum(1) > 0).astype(float)
    s0 = torch.tensor(((alive > 0) & (prev == 0)).astype(np.float32))
    with torch.no_grad():
        lg, h = pol.step(torch.from_numpy(o), h, s0)
        parts = torch.stack([torch.distributions.Categorical(logits=l).sample() for l in lg], -1)
    n0 = len(env.ep_log)
    r, d, v, _ = env.step(flat_action(parts.numpy(), sizes).reshape(E, 1))
    prev = v[:, 0] * (1 - d[:, 0]); now = time.time()
    new, di = env.ep_log[n0:], list(np.flatnonzero(d[:, 0]))
    for i in range(E):
        rec = env.last_rec[i]
        if rec.get("wait"): continue
        buf[i].append(rec); tw[i].append(now)
        if d[i, 0]:
            ep = new[di.index(i)] if i in di and len(new) == len(di) else None
            name = f"{a.session}_a{i}_e{ne[i]}"
            json.dump({"dt": 0.1, "total": 100, "policy": a.policy, "speed": 1, "arena": i, "centre_x": 3000 + 60 * i, "t_first_wall": tw[i][0],
                       "tw": tw[i], "ep": ep, "frames": buf[i]}, open(f"{R}/{name}.json", "w"))
            out.append([name, ep]); print(f"{time.strftime('%H:%M:%S')} {name}: {len(buf[i]) / 10:.0f} s, ep {ep}", flush=True)
            buf[i], tw[i] = [], []; ne[i] += 1
print(f"session {a.session}: {len(out)} games, clears {sum(1 for _, e in out if e and e[3] == 1)}", flush=True)
env.close()
