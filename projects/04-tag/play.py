"""Play games with a trained model and print what happened. The game rules come from the model file (its training settings).

  python play.py models/round2000.pt --games 256                      Chaser network vs Evader network in the copy
  python play.py models/round2000.pt --games 256 --vs-script         also each network against the hand-written bot of the other role
  python play.py models/round2000.pt --real --games 16 --record games  on a real Minecraft server (filming server, RCON_PASSWORD set),
                                                                      every 0.1 s saved to games/game_XX.json

Actions are sampled from the networks, as in training. The real-server player supports the rules of try 4 (all models in models/,
not models/earlier_tries/): both bots always know where the other is, no blocks.
"""
import argparse, json, os, subprocess, time
import numpy as np, torch
from train import Env, Net, HID, play as play_sim, sample

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--games", type=int, default=256); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--envs", type=int, default=32); ap.add_argument("--procs", type=int, default=4)
ap.add_argument("--vs-script", action="store_true"); ap.add_argument("--real", action="store_true"); ap.add_argument("--record", default="")
a = ap.parse_args()
torch.manual_seed(a.seed); torch.set_num_threads(2)

ck = torch.load(a.model, map_location="cpu", weights_only=False); s = ck["args"]
L = lambda k, d: [int(x) for x in str(s.get(k, d)).split(",")]
cfg = {"half": s["half"], "walls": L("walls", "0,0"), "pillars": L("pillars", "0,0"), "boxes": L("boxes", "0,0"), "box": L("box", "2,3"), "T": s["Tgame"],
       "freeze": s.get("freeze", 0), "dist": L("dist", "10,16"), "wool": s.get("wool", 0), "dig": s.get("dig", 1.2), "surv": s.get("surv", 0),
       "full": s.get("full", 0), "rspeed": s.get("rspeed", 0)}


def nets_for(obs, gdim, nvec):
    out = []
    for k in ("tagger", "runner"):
        n = Net(obs, gdim, nvec); n.load_state_dict(ck[k]); n.eval(); out.append(n)
    return out


if not a.real:
    env = Env(a.envs, a.procs, a.seed * 1000, dict(cfg, script=""))
    tagger, runner = nets_for(env.OBS, env.GDIM, env.NVEC)
    w, eps = play_sim(env, tagger, runner, a.games, dict(cfg, script=""))
    ln = np.mean([e["len"] / 20 for e in eps])
    print(f"{a.model} (round {ck['iter']}), {len(eps)} games in the copy: Chaser wins {w:.1%}, Evader wins {1 - w:.1%}, mean game {ln:.1f} s")
    if a.vs_script:
        w, _ = play_sim(env, tagger, None, a.games, dict(cfg, script="runner", rknow=0)); print(f"  Chaser network vs hand-written Evader: Chaser wins {w:.1%}")
        w, _ = play_sim(env, None, runner, a.games, dict(cfg, script="tagger")); print(f"  hand-written Chaser vs Evader network: Evader wins {1 - w:.1%}")
    env.close()
    raise SystemExit

# ---- real server: tag_real.js plays the same game with two real Minecraft clients (Bot01 = Chaser, Bot02 = Evader)
if not cfg["full"] or cfg["wool"]:
    raise SystemExit("the real-server player supports only the try-4 rules (full information, no blocks)")
if a.record: os.makedirs(a.record, exist_ok=True)
p = subprocess.Popen(["node", os.path.join(HERE, "tag_real.js")], cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def call(m):
    p.stdin.write(json.dumps(m) + "\n"); p.stdin.flush(); line = p.stdout.readline()
    if not line: raise RuntimeError("tag_real.js ended")
    r = json.loads(line)
    if "error" in r: raise RuntimeError(r["error"])
    return r


r = call({"cmd": "init", "seed": a.seed, "cfg": cfg}); OBS = r["OBS"]
nets = nets_for(OBS, r["GDIM"], r["NVEC"])
h = torch.zeros(2, HID); snaps = [r["snap"]]; tw = [time.time()]; g = 0; tags = 0
with torch.no_grad():
    while g < a.games:
        obs = torch.tensor(r["obs"], dtype=torch.float32).view(2, OBS); act = []
        for k, net in enumerate(nets):
            lo, h2 = net.act(obs[k:k + 1], h[k:k + 1]); h[k] = h2[0]; act.append(sample(lo)[0][0].tolist())
        r = call({"cmd": "step", "a": act, "again": g + 1 < a.games}); snaps.append(r["snap"]); tw.append(time.time())
        if r["gdone"][0]:
            e = r["eps"][0]; tags += e["tag"]
            if a.record: json.dump({"ep": e, "cfg": cfg, "snaps": snaps, "tw": tw}, open(f"{a.record}/game_{g:02d}.json", "w"))
            print(f"game {g}: {e['len'] / 20:.1f} s | {'TAGGED' if e['tag'] else 'Evader survived'} | closest {e['minDist']:.1f} blocks", flush=True)
            g += 1; h[:] = 0; snaps = [r["snap2"]] if "snap2" in r else []; tw = [time.time()]
p.stdin.close(); p.wait(timeout=30)
print(f"{g} games on the server: Chaser {tags}, Evader {g - tags}")
