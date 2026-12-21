"""Show games recorded in the copy (record_sim.py) on a real Minecraft server (tag_real.js puppet mode). Used for tries 1 and 2 of the video,
whose rules (blocks, limited sight) the real-server player in tag_real.js does not support.
usage: python replay_in_minecraft.py <out_dir> <rec.json> [<rec.json> ...]     (filming server running, RCON_PASSWORD set)
Positions come from the copy; the footage is a training game shown in Minecraft and is labelled as such in the video."""
import sys, os, json, subprocess
out, recs = sys.argv[1], sys.argv[2:]; os.makedirs(out, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
p = subprocess.Popen(["node", os.path.join(HERE, "tag_real.js")], cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
for g, rec in enumerate(recs):
    cfg = json.load(open(rec)).get("cfg", {})
    p.stdin.write(json.dumps({"cmd": "puppet", "rec": os.path.abspath(rec), "cfg": cfg}) + "\n"); p.stdin.flush(); r = json.loads(p.stdout.readline())
    if "error" in r: raise RuntimeError(r["error"])
    json.dump({"ep": r["ep"], "cfg": r["cfg"], "snaps": r["snaps"], "tw": r["tw"], "src": os.path.basename(rec), "puppet": True}, open(f"{out}/game_{g:02d}.json", "w"))
    print(f"game {g}: {os.path.basename(rec)} {len(r['snaps']) / 10:.1f} s tag {r['ep']['tag']}", flush=True)
p.stdin.close(); p.wait(timeout=30)
