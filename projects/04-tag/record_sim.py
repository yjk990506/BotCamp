"""Record games of a trained model in the copy (tag_env.js), to show them in Minecraft with replay_in_minecraft.py.
usage: python record_sim.py <ckpt> <out_dir> <games> [seed] [key=value ...]     (key=value overrides a game setting, e.g. T=60)
Game rules come from the checkpoint's training arguments. Writes <out_dir>/rec_XX.json {snaps, ep, cfg} and prints one line per game."""
import sys, os, json, math, subprocess, torch
from train import Net, sample, HID, MC
ckpt, out, G = sys.argv[1], sys.argv[2], int(sys.argv[3]); seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
os.makedirs(out, exist_ok=True); torch.set_num_threads(1); torch.manual_seed(seed)
ck = torch.load(ckpt, map_location="cpu", weights_only=False); a = ck["args"]; L = lambda k, d: [int(x) for x in str(a.get(k, d)).split(",")]
cfg = {"half": a["half"], "walls": L("walls", "0,0"), "pillars": L("pillars", "0,0"), "boxes": L("boxes", "0,0"), "box": L("box", "2,3"), "T": a["Tgame"], "freeze": a.get("freeze", 0),
       "dist": L("dist", "10,16"), "wool": a.get("wool", 0), "dig": a.get("dig", 1.2), "full": a.get("full", 0), "rspeed": a.get("rspeed", 0)}
for kv in sys.argv[5:]: k, v = kv.split("="); cfg[k] = json.loads(v)
p = subprocess.Popen(["node", "tag_env.js"], cwd=MC, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
call = lambda m: (p.stdin.write(json.dumps(m) + "\n"), p.stdin.flush(), json.loads(p.stdout.readline()))[2]
r = call({"cmd": "init", "k": 1, "seed": seed, "cfg": dict(cfg, script="", rec=True)}); O = r["OBS"]; nets = []
for k in ("tagger", "runner"):
    n = Net(O, r["GDIM"], r["NVEC"]); n.load_state_dict(ck[k]); n.eval(); nets.append(n)
h = torch.zeros(2, HID); sn = []; g = 0
with torch.no_grad():
    while g < G:
        obs = torch.tensor(r["obs"]).view(2, O); act = []
        for s, net in enumerate(nets):
            lo, h2 = net.act(obs[s:s + 1], h[s:s + 1]); h[s] = h2[0]; act.append(sample(lo)[0][0].tolist())
        r = call({"cmd": "step", "a": act}); sn.append(r["snap"])
        if r["gdone"][0]:
            e = r["eps"][0]; dd = [math.hypot(x["bots"][0][0] - x["bots"][1][0], x["bots"][0][1] - x["bots"][1][1]) for x in sn]
            json.dump({"snaps": sn, "ep": e, "cfg": cfg}, open(f"{out}/rec_{g:02d}.json", "w"))
            print(f"rec_{g:02d} len {e['len'] / 20:.1f}s tag {e['tag']} near<5 {sum(d < 5 for d in dd) / 10:.1f}s placed {e['placed0']}/{e['placed1']} broken {e['broken0']}/{e['broken1']} seen {e['seenTicks'] / 20:.1f}s", flush=True)
            g += 1; h[:] = 0; sn = []
p.stdin.close()
