"""Play games with a trained model and print what happened.

  python play.py models/5_iter4000_final.pt --games 400              in the copy
  python play.py models/5_iter4000_final.pt --games 20 --real --record games.json --names Bot01,Bot02
                                                                      on a local Minecraft server (common/minecraft), every step saved

--delay: Red's start delay in steps (25 = 2.5 s, the level training reached). Actions are sampled from the networks, as in training.
"""
import argparse, collections, json
import numpy as np, torch
from games.duel import Duel, EP_COLS
from train import RolePolicy

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--games", type=int, default=400); ap.add_argument("--envs", type=int, default=32); ap.add_argument("--procs", type=int, default=2)
ap.add_argument("--delay", type=int, default=25); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--real", action="store_true"); ap.add_argument("--port", type=int, default=25565); ap.add_argument("--rcon", type=int, default=25575)
ap.add_argument("--names", help="bot names on the real server, e.g. Bot01,Bot02"); ap.add_argument("--film", action="store_true", help="real server: see-through upper walls")
ap.add_argument("--record", help="write every step of every game to this json (positions, health, events, room layout)")
a = ap.parse_args()
ex = {"DELAY_START": str(a.delay), **({"RECORD": "1"} if a.record else {}), **({"BOT_NAMES": a.names} if a.names else {}), **({"FILM": "1"} if a.film else {})}
E = 1 if a.real else a.envs
env = Duel(n_env=E, sim=not a.real, procs=1 if a.real else a.procs, port=a.port, rcon=a.rcon, extra_env=ex)
pol = RolePolicy(env.OBS, env.N_ACTIONS); pol.load_state_dict(torch.load(a.model, weights_only=True)); pol.eval(); torch.manual_seed(a.seed); torch.set_num_threads(1)
games, cur = [], [[] for _ in range(E)]
while len(env.ep_log) < a.games:
    with torch.no_grad():
        act = torch.distributions.Categorical(logits=pol(torch.from_numpy(env.observe()))[0]).sample().numpy()
    env.step(act)
    if a.record:
        for i, r in enumerate(env.last_rec):
            if r.get("wait"): continue
            cur[i].append(r)
            if r.get("final"): games.append(cur[i]); cur[i] = []
env.close()
eps = [dict(zip(EP_COLS, e)) for e in env.ep_log[:a.games]]; n = len(eps)
red = [e for e in eps if e["winner"] == "red"]
print(f"{n} games: Red won {len(red)} ({len(red) / n:.1%}), Blue won {n - len(red)}")
print("how Red died:", dict(collections.Counter(e["red_cause"] for e in red)))
print(f"dangers removed: {sum(e['dangers_removed'] for e in eps)} of {sum(e['dangers'] for e in eps)}; mean game {np.mean([e['steps'] for e in eps]) / 10:.1f} s")
if a.record:
    json.dump({"model": a.model, "games": games, "results": eps, "dt": 0.1}, open(a.record, "w")); print("saved", a.record)
