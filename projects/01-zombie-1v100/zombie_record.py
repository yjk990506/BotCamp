"""Record one 1-vs-100-zombies episode with a trained policy for video: runs zombie_env.js on the demo server (port 25566) at
real time and writes every step (0.1 s) of the agent, zombies, events (swing/shot/block/kill) and placed blocks to JSON.
Usage: python zombie_record.py <policy.pt> <out.json> [max seconds] [--total 100]"""
import argparse, json, os, time
import numpy as np, torch
from train import Policy
from games.mczombie import Mczombie

ap = argparse.ArgumentParser()
ap.add_argument("policy"); ap.add_argument("out"); ap.add_argument("max_s", type=float, nargs="?", default=150)
ap.add_argument("--total", type=int, default=100); ap.add_argument("--greedy", action="store_true")
ap.add_argument("--speed", type=float, default=1.0, help="game speed (0.5 = half speed, for smooth screen recording on the software-rendered client)")
ap.add_argument("--kit", default="basic", help="basic = sword + shield + regen; full = sword, axe, bow, shield and blocks")
ap.add_argument("--world", type=float, default=1.0, help="PLACEHOLDER ONLY: world tick rate as a fraction of the bot clock (0.5 = the lagged-training condition, not a fair run)")
ap.add_argument("--name", default="", help="bot username (e.g. Bot01, so the recording client shows its skin and name tag)")
a = ap.parse_args()
env = Mczombie(n_env=1, speed=a.speed, total=a.total, steps=int(a.max_s * 10), wave=100, kit=a.kit,
               extra_env={"MC_PORT": "25566", "RCON_PORT": "25576", "Z_RECORD": "1", "Z_PREFIX": "zr", "Z_PRETTY": "1", "Z_TIME": "12550",   # sunset: zombies do not burn (12550/12700 no damage in 20 s; 12400 and earlier burn), far brighter than midnight
                           **({"Z_NAME": a.name} if a.name else {})})
env.observe()
if a.world != 1.0:
    import subprocess; subprocess.run(['node', os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../common/minecraft/rcon.js'), '25576', f'tick rate {20 * a.speed * a.world}'], capture_output=True)
pol = Policy(env.OBS, n_actions=env.N_ACTIONS); pol.load_state_dict(torch.load(a.policy)); pol.eval()
frames, started, t0 = [], False, time.time(); tw = []
while True:
    with torch.no_grad():
        logits, _ = pol(torch.from_numpy(env.observe()))
        act = logits.argmax(-1) if a.greedy else torch.distributions.Categorical(logits=logits).sample()
    env.step(act.numpy())
    rec = env.last_rec[0]
    if rec.get("wait"):
        if started: break
        continue
    if not started: t_first = time.time()
    started = True
    frames.append(rec); tw.append(time.time())   # wall time of every frame: replay_cam.py maps frames to replay ticks with it
    if rec.get("final"): break
last = frames[-1]
print(f"recorded {len(frames) / 10:.1f} s (game time) in {time.time() - t0:.0f} s wall; kills {last['kills']}, blocks {len(last['placed'])}, hp {last['a'][4] if last['a'] else 0}")
json.dump({"dt": 0.1, "total": a.total, "policy": a.policy, "speed": a.speed, "t_first_wall": t_first, "tw": tw, "frames": frames}, open(a.out, "w"))
env.close()
