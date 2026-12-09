"""Record 1-vs-100-skeleton episodes with a trained recurrent policy for video, like project 01's zombie_record.py:
runs skel_env.js on the demo server (port 25566) at real time with the real 1v100 spawn (Z_SPAWN_FIX=1) and writes every step (0.1 s)
of the bot, skeletons and events to JSON. The GRU hidden state is carried through the episode exactly as in train_rmappo.py.
Usage: python skel_record.py <ckpt.pt|random> <out.json> [max_seconds=600] [--greedy]
"random" = a freshly initialised network (the untrained bot)."""
import argparse, json, time
import numpy as np, torch
from train_rmappo import RecNet, flat_action
from games.mcskel import Mcskel, N_MOVE, N_JUMP, N_TURN

ap = argparse.ArgumentParser()
ap.add_argument("policy"); ap.add_argument("out"); ap.add_argument("max_s", type=float, nargs="?", default=600)
ap.add_argument("--greedy", action="store_true"); ap.add_argument("--name", default="Bot01"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--time", default="5000"); ap.add_argument("--theme", default="desert")
a = ap.parse_args()
torch.manual_seed(a.seed)
env = Mcskel(n_env=1, speed=1, total=100, steps=int(a.max_s * 10), kit="sword", rew="skel2",
             extra_env={"MC_PORT": "25566", "RCON_PORT": "25576", "Z_RECORD": "1", "Z_PREFIX": "sr", "Z_PRETTY": "1", "Z_SPAWN_FIX": "1",
                        "Z_TIME": a.time, "Z_NAME": a.name, "Z_THEME": a.theme})
sizes = [N_MOVE, N_JUMP, N_TURN, env.n_use]
pol = RecNet(env.OBS, sizes, 128)
if a.policy != "random": pol.load_state_dict(torch.load(a.policy)["actor"])
pol.eval(); h = torch.zeros(1, 128)
frames, started, t0, tw, prev_valid = [], False, time.time(), [], 0.0
while True:
    o = env.observe().reshape(1, -1)
    alive = float(np.abs(o).sum() > 0); s0 = torch.tensor([1.0 if (alive and prev_valid == 0) else 0.0])
    with torch.no_grad():
        logits, h = pol.step(torch.from_numpy(o), h, s0)
        parts = torch.stack([lg.argmax(-1) if a.greedy else torch.distributions.Categorical(logits=lg).sample() for lg in logits], -1)
    r, d, valid, _ = env.step(flat_action(parts.numpy(), sizes).reshape(1, 1))
    prev_valid = float(valid[0, 0]) * (1.0 - float(d[0, 0]))
    rec = env.last_rec[0]
    if rec.get("wait"):
        if started: break
        continue
    if not started: t_first = time.time()
    started = True
    frames.append(rec); tw.append(time.time())
    if d[0, 0]: break
ep = env.ep_log[-1] if env.ep_log else None
print(f"recorded {len(frames) / 10:.1f} s game time in {time.time() - t0:.0f} s wall; episode {ep}")
json.dump({"dt": 0.1, "total": 100, "policy": a.policy, "speed": 1, "t_first_wall": t_first, "tw": tw, "ep": ep, "frames": frames}, open(a.out, "w"))
env.close()
