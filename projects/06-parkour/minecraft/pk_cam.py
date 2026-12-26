"""Parkour: camera keyframes for one filmed scene of a Flashback replay (recorded by pk_film.sh), written as the replay's editor state,
plus <clip>.json / <clip>.cam.json for replay_export.sh.
usage: pk_cam.py <replay name> <scene tag> <clip name> [shots.json]
  shots: [{"t": seconds after the build starts | "run": seconds after the run starts, "mode": "build" | "chase" | "follow" | "side" | "drone", "lane": i, ...}]
  default: build shot while the course appears, then a chase shot behind all lanes.
Camera = smoothed target (no live filming, so it can be changed any time)."""
import sys, os, json, math, zipfile, bisect
H = os.environ.get("BOTCAMP_HOME", os.path.expanduser("~/botcamp"))   # working folder: lab/ (this project), mc/ (server, client, node_modules); R = f"{H}/lab/watch/replay"
name, tag, clip = sys.argv[1], sys.argv[2], sys.argv[3]
shots = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else [{"t": 0, "mode": "build"}, {"run": -0.3, "mode": "chase"}]
DEFAULT = [{"t": 0, "mode": "build"}, {"run": -0.3, "mode": "chase"}]
if isinstance(shots, dict): shots.setdefault("default", DEFAULT)
meta = json.load(open(f"{R}/{name}.meta.json")); zmeta = json.loads(zipfile.ZipFile(meta["replay"]).read("metadata.json"))
import glob
# tag "ALL": every scene of the replay in one export (cuts at each scene start); else one scene
SCS = [json.load(open(f)) for f in glob.glob(f"{R}/{name}_s/*.json")] if tag == "ALL" else [json.load(open(f"{R}/{name}_s/{t}.json")) for t in tag.split(",")]   # ALL | tag | tag1,tag2,...
SCS.sort(key=lambda s_: s_["t_build0"])
OFF = float(os.environ.get("CAM_OFF", 0.3)); PAD_T = float(os.environ.get("CAM_TAIL", 1.6))
tk = lambda w: zmeta["total_ticks"] - (meta["t_kick"] + OFF - w) * 20
w0 = (SCS[0].get("t_pre") or SCS[0]["t_build0"]) - 0.3; w1 = max(L["t_end"] for L in SCS[-1]["lanes"]) + PAD_T
base = shots; shots = []
for sc_ in SCS:
    lst = base.get(sc_["tag"], base.get("default")) if isinstance(base, dict) else base   # per-scene shot lists: {"tag": [...], "default": [...]}
    for s in lst:
        s2 = dict(s, sc=sc_); s2["w"] = sc_["t_build0"] + s["t"] if "t" in s else (sc_["t_pre"] + s["pre"] if "pre" in s else sc_["t_run0"] + s["run"]); shots.append(s2)
shots.sort(key=lambda s: s["w"])
def use(sc_):
    global sc, X0, OY, Z0, LANE, nl, plats, zmin, zmax, ymid, xs
    sc = sc_; X0, OY, Z0 = sc["origin"]; LANE = sc["lane"]; nl = len(sc["lanes"])
    plats = sc["plats"]; zmin = min(p[2] for p in plats); zmax = max(p[2] for p in plats); ymid = sum(p[1] for p in plats) / len(plats); xs = [p[0] for p in plats]
use(SCS[0])


def lane_pos(i, w):
    """world position of lane i's bot at wall time w (pad centre before the run, last frame after)"""
    L = sc["lanes"][i]; F = L["frames"]; ox = X0 + i * LANE
    if not F or w <= F[0][0]: return (ox + 0.5, OY + 65.0, Z0 + 0.5)
    T = [f[0] for f in F]; j = bisect.bisect_right(T, w) - 1
    if j >= len(F) - 1:
        f = F[-1]; fall = max(0.0, w - f[0]) if L["fell"] else 0.0   # a fallen bot keeps falling out of shot
        return (ox + f[1], OY + f[2] - 20 * fall * fall, Z0 + f[3])
    a, b = F[j], F[j + 1]; k = (w - a[0]) / max(1e-6, b[0] - a[0])
    return tuple(o + p + (q - p) * k for o, p, q in zip((ox, OY, Z0), a[1:4], b[1:4]))


def shot(S, w):
    m = S["mode"]; lanes = [S["lane"]] if "lane" in S and S["lane"] < nl else list(range(nl))
    P = [lane_pos(i, w) for i in lanes]
    # a fallen bot is no longer followed (camera stays at its last platform height)
    P = [p if p[1] > OY + ymid - 6 else (p[0], OY + ymid, p[2]) for p in P]
    cx = sum(p[0] for p in P) / len(P); cy = sum(p[1] for p in P) / len(P); cz = sum(p[2] for p in P) / len(P)
    if m == "portrait":   # close front view of one bot standing still, centred: lane i's pad or MAKER at the finish ("who": "maker")
        if S.get("who") == "maker":
            bx, by, bz = sc.get("maker_at") or (X0 - 7 + 0.5, OY + 67, Z0 + 0.5); fz = 1   # MAKER faces +z (towards the runners)
        else:
            bx, by, bz = lane_pos(S["lane"], w); fz = -1                                  # runners face -z
        EYE = 1.62   # Flashback puts the camera's eye 1.62 above the keyframe position: lower both points so the eye is at mid-body height
        return [bx + S.get("ox", -0.9), by + 1.0 - EYE, bz + fz * S.get("dist", 3.9)], [bx, by + 0.95 - EYE, bz]
    if m == "side34":    # fixed 3/4 view of the whole course from the side (time-lapse), like a game arena camera
        mx = X0 + 0.5; zc = Z0 + (zmin + zmax) / 2
        return [mx - S.get("side", 15), OY + ymid + S.get("h", 9), zc + S.get("back", 9)], [mx + 1, OY + ymid - 1, zc - 1]
    if m == "build":    # high behind the pads, looking down the whole course of all lanes
        mx = X0 + (nl - 1) * LANE / 2 + 0.5   # centred: MAKER stands past the finish, between the lanes
        return [mx + S.get("ox", 0), OY + 64 + S.get("h", 10), Z0 + S.get("back", 15)], [mx, OY + ymid, Z0 + (zmin + zmax) / 2 - 2]
    if m == "chase":    # behind and above the runners, looking ahead along the lanes
        return [cx + S.get("ox", 0), cy + S.get("h", 4.5), cz + S.get("dist", 11)], [cx, cy + 0.6, cz - S.get("ahead", 8)]
    if m == "follow":   # one runner, close behind
        return [cx + S.get("ox", 1.0), cy + S.get("h", 5.2), cz + S.get("dist", 7.0)], [cx, cy + 0.8, cz - S.get("ahead", 4)]   # above the ceiling blocks (platform + 3..4): lower cameras flew through them
    if m == "side":     # beside the lanes (from -x), tracking z
        return [X0 + min(xs) - S.get("dist", 12), cy + S.get("h", 2.5), cz - 1.0], [cx, cy + 0.5, cz - 1.5]
    if m == "drone":    # high above, looking down at the runners
        return [cx + 2, cy + S.get("h", 14), cz + S.get("dist", 8)], [cx, cy, cz - 2]
    raise ValueError(m)


k0, k1 = math.ceil(tk(w0)), math.floor(tk(w1)); rows = []; cam = aim = None; prev = None
for tick in range(k0, k1 + 1):
    w = meta["t_kick"] + OFF - (zmeta["total_ticks"] - tick) / 20
    el = [s for s in shots if s["w"] <= w]; S = el[-1] if el else shots[0]
    use(S["sc"]); want, look = shot(S, w); cut = S is not prev
    tau = S.get("tau", 0.45); kk = 1 - math.exp(-0.05 / tau); ka = 1 - math.exp(-0.05 / S.get("tau_aim", 0.3))
    if cut or cam is None: cam, aim = list(want), list(look)
    else: cam = [c + (x - c) * kk for c, x in zip(cam, want)]; aim = [c + (x - c) * ka for c, x in zip(aim, look)]
    rows.append((tick, cut, list(cam), list(aim))); prev = S
keys = {}; yawU = None
for i, (tick, cut, c, a) in enumerate(rows):
    before_cut = i + 1 < len(rows) and rows[i + 1][1]
    if not (cut or before_cut or (tick - k0) % 2 == 0 or i == len(rows) - 1): continue
    dx, dy, dz = a[0] - c[0], a[1] - c[1], a[2] - c[2]
    yaw = math.degrees(math.atan2(-dx, dz)); pitch = -math.degrees(math.atan2(dy, math.hypot(dx, dz)))
    if yawU is not None and not cut: yaw += 360 * round((yawU - yaw) / 360)
    yawU = yaw
    keys[tick] = {"position": [round(v, 3) for v in c], "yaw": round(yaw, 3), "pitch": round(pitch, 3), "roll": 0.0, "type": "camera",
                  "interpolation_type": "HOLD" if before_cut else "SMOOTH"}
fov = float(os.environ.get("CAM_FOV", 60))
state = {"replayVisuals": {"showChat": False, "showBossBar": False, "showTitleText": False, "showScoreboard": False, "showActionBar": False, "showHotbar": False,
    "renderBlocks": True, "renderEntities": True, "renderPlayers": True, "renderParticles": True, "renderSky": True, "skyColour": [0.0, 1.0, 0.0],
    "renderNametags": False, "renderBeaconBeams": True, "overrideFog": False, "overrideFogStart": 0.0, "overrideFogEnd": 256.0, "overrideFogColour": False,
    "fogColour": [0.0, 1.0, 0.0], "overrideFov": True, "overrideFovAmount": fov, "overrideCameraShake": False, "cameraShakeSplitParams": False,
    "cameraShakeYFrequency": 1.0, "cameraShakeYAmplitude": 1.0, "cameraShakeXFrequency": 1.0, "cameraShakeXAmplitude": 1.0, "overrideRoll": False,
    "overrideRollAmount": 0.0, "overrideWeatherMode": "CLEAR", "overrideTimeOfDay": -1, "overrideNightVision": False, "ruleOfThirdsGuide": False,
    "centerGuide": False, "cameraPath": False, "sizing": "KEEP_ASPECT_RATIO", "changeAspectRatio": "ASPECT_16_9", "disableServerResourcePack": False},
  "sceneLock": {}, "scenes": [{"name": "Scene 1", "keyframeTracks": [{"keyframeType": "CAMERA", "keyframesByTick": {str(k): v for k, v in sorted(keys.items())},
    "enabled": True, "customColour": 0}], "exportStartTicks": k0, "exportEndTicks": k1, "history": {"entries": [], "position": 0}}],
  "sceneIndex": 0, "zoomMin": 0.0, "zoomMax": 1.0, "usedByPaths": [meta["replay"]]}
p = f"{H}/mc/client/flashback/editor_states/{zmeta['uuid']}.json"; os.makedirs(os.path.dirname(p), exist_ok=True); json.dump(state, open(p, "w"))
json.dump({"replay": meta["replay"]}, open(f"{R}/{clip}.json", "w"))
json.dump({"start": k0, "end": k1, "uuid": zmeta["uuid"], "w0": w0, "w1": w1, "vw": (zmeta["total_ticks"] - k0) / 20 - (meta["t_kick"] + OFF),   # video second = wall time + vw
           "scenes": {s_["tag"]: {"v_pre": (tk(s_["t_pre"]) - k0) / 20 if s_.get("t_pre") else None, "v_build": (tk(s_["t_build0"]) - k0) / 20, "v_run": (tk(s_["t_run0"]) - k0) / 20,
                                   "v_end": [(tk(L["t_end"]) - k0) / 20 for L in s_["lanes"]],
                                   "v_blocks": [(tk(t) - k0) / 20 for t in s_["t_blocks"]]} for s_ in SCS}}, open(f"{R}/{clip}.cam.json", "w"))
print(clip, f"ticks {k0}..{k1} ({(k1 - k0) / 20:.1f} s), {len(keys)} keyframes")
