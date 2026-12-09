# Write the camera path for a Flashback replay (recorded by replay_record.sh) as editor-state keyframes, computed from the episode log.
# Nothing is filmed live: the camera is computed afterwards, so it can be changed any time and the export is frame-perfect.
# Usage: replay_cam.py <name> [schedule.json] [--offset S]
#   schedule: [{"t": game seconds | "k": kill count | "te": seconds before the end, "mode": "follow"|"wide"|"top"|"orbit", ...params}, ...]
#   (hard cuts between entries); default = follow
#   --fov F: field of view (default 50)   --tag T: write watch/replay/T.cam.json instead of <name>.cam.json
#   --centre X,Y,Z: arena centre in the world (default 3000,-60,0 = zombie arena and skeleton arena 0; skeleton arena k = 3000+60k,-60,0); "aim_h" in a wide shot = height the camera looks at
#   --noplayers: hide players (first-person 'fp' shots: the camera sits in the bot's head)
#   --dark: no night vision (night scenes lit by lamps)
#   --offset: seconds added to the log->replay tick mapping (kick latency), default 0.3
# Writes mc/client/flashback/editor_states/<replay uuid>.json and watch/replay/<name>.cam.json (export range in ticks).
import json, sys, math, zipfile, os
H = os.environ['BOTCAMP_WORK']; name = sys.argv[1]   # workspace folder (lab/, mc/client/ inside)
args = [a for i, a in enumerate(sys.argv[2:], 2) if not a.startswith('--') and sys.argv[i - 1] not in ('--offset', '--fov', '--tag', '--centre')]
off = float(sys.argv[sys.argv.index('--offset') + 1]) if '--offset' in sys.argv else 0.3
fov = float(sys.argv[sys.argv.index('--fov') + 1]) if '--fov' in sys.argv else 50.0   # vertical field of view; ~70 suits 1080x1920 exports
tag = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else name   # name of the .cam.json written (several cameras for one replay)
sched = json.load(open(args[0])) if args else [{"t": 0, "mode": "follow"}]
d = json.load(open(f'{H}/lab/watch/replay/{name}.json')); meta = json.loads(zipfile.ZipFile(d['replay']).read('metadata.json'))
AX, AY, AZ = map(float, sys.argv[sys.argv.index('--centre') + 1].split(',')) if '--centre' in sys.argv else (3000.0, -60.0, 0.0); DT = d['dt']
fr = d['frames']; pos = []; last = (0.0, 0.0); hy = []; lasthy = (0.0, 0.0)
for f in fr:
    if f.get('a'): last = (f['a'][0], f['a'][2]); lasthy = (f['a'][1], f['a'][3])   # a = [x, y, z, yaw (mineflayer radians), ...]
    pos.append(last); hy.append(lasthy)
N = len(fr)
# wall time of each log frame: recorded ("tw") or estimated (frames take ~1-2% longer than DT; the run ends ~2.5 s before the kick)
tw = d.get('tw') or [d['t_first_wall'] + i * (d['t_kick'] - 2.5 - d['t_first_wall']) / (N - 1) for i in range(N)]
tk = lambda w: meta['total_ticks'] - (d['t_kick'] + off - w) * 20      # wall time -> replay tick (client ticks at 20/s)
tick0 = tk(tw[0])                                                       # replay tick of log frame 0
import bisect
def gtime(tick):                             # replay tick -> game time (log seconds), through the frames' wall times
    w = d['t_kick'] + off - (meta['total_ticks'] - tick) / 20; j = min(max(bisect.bisect_right(tw, w) - 1, 0), N - 2)
    return (j + min(max((w - tw[j]) / max(1e-6, tw[j + 1] - tw[j]), 0), 1)) * DT
def at(t):                                   # agent position (arena-relative) at game time t, linear between log frames
    x = min(max(t / DT, 0), N - 1); i = min(int(x), N - 2); k = x - i
    return (pos[i][0] + (pos[i + 1][0] - pos[i][0]) * k, pos[i][1] + (pos[i + 1][1] - pos[i][1]) * k)
def smooth(t, win=1.2, n=12):                # average of the last `win` seconds
    xs = [at(t - win * j / n) for j in range(n + 1)]; return (sum(p[0] for p in xs) / len(xs), sum(p[1] for p in xs) / len(xs))
def fp_view(t, win, n=24):                   # first person: centred average of the bot's eye height and facing (unit vectors), its jitter removed
    ts = [t - win / 2 + win * j / n for j in range(n + 1)]; ix = [min(max(int(round(u / DT)), 0), N - 1) for u in ts]
    vx = sum(-math.sin(hy[i][1]) for i in ix); vz = sum(-math.cos(hy[i][1]) for i in ix); y = sum(hy[i][0] for i in ix) / len(ix)
    return math.atan2(vx, vz), y
def shot(S, t):                              # -> camera position, aim point (world coords)
    x, z = smooth(t, S.get('win', 1.2)); m = S['mode']
    if m == 'fp':                              # the bot's eyes (the bot itself is hidden with --noplayers)
        x, z = smooth(t + 0.25, 0.5); ang, y = fp_view(t, S.get('ywin', 3.0)); p = math.radians(S.get('pitch', 9)); ey = AY + S.get('eye', 1.62) + 0.5 * y
        return [AX + x, ey, AZ + z], [AX + x + math.sin(ang) * 20, ey - math.tan(p) * 20, AZ + z + math.cos(ang) * 20]
    if m == 'wide':
        a = S.get('yaw0', 0.2) + t * S.get('spin', 0.03); R = S.get('dist', 19)
        k = S.get('track', 0.4)                 # how much the aim follows the agent (0 = locked on the arena centre: steady drone for fast-forward)
        ox, oz = S.get('ox', 0), S.get('oz', 0)   # shift the point the camera circles and looks at (e.g. a tower in a corner)
        return [AX + ox + math.sin(a) * R, AY + S.get('h', 15), AZ + oz + math.cos(a) * R], [AX + ox + x * k, AY + S.get('aim_h', 0), AZ + oz + z * k]
    if m == 'orbit':                           # slow circle around the agent (hero shot)
        a = S.get('yaw0', 0.6) + (t - S['t']) * S.get('spin', 0.12); R = S.get('dist', 6)
        px = max(-11.3, min(11.3, x + math.sin(a) * R)); pz = max(-11.3, min(11.3, z + math.cos(a) * R))
        return [AX + px, AY + S.get('h', 3.2), AZ + pz], [AX + x, AY + 1.2, AZ + z]
    if m == 'top': return [AX, AY + S.get('h', 34), AZ + 0.01], [AX, AY, AZ]
    r = math.hypot(x, z); w = min(1, r / 8); ang = S.get('ang', 0.7)          # follow: camera on the arena-centre side of the agent
    dx = math.sin(ang) * (1 - w) - (x / r if r else 0) * w; dz = math.cos(ang) * (1 - w) - (z / r if r else 0) * w
    n = math.hypot(dx, dz) or 1; dist = S.get('dist', 7)
    px = max(-11.3, min(11.3, x + dx / n * dist)); pz = max(-11.3, min(11.3, z + dz / n * dist))
    return [AX + px, AY + S.get('h', 4.5), AZ + pz], [AX + x, AY + 1.2, AZ + z]
T_end = (N - 1) * DT
def when(s_):                                # entry start: "t" game seconds | "k" first time kills >= k | "te" seconds before the end
    if 'k' in s_: return next((i * DT for i, f in enumerate(fr) if f.get('kills', 0) >= s_['k']), None)
    if 'te' in s_: return max(0, T_end - s_['te'])
    return s_['t']
sched = sorted([dict(s_, t=when(s_)) for s_ in sched if when(s_) is not None], key=lambda s_: s_['t'])
STEP = 2; k_first = math.ceil(tick0); k_last = math.floor(tk(tw[-1]))
rows = []; prevS = None; cam = None                      # one camera sample per replay tick
for tick in range(k_first, k_last + 1):
    t = gtime(tick); el = [s for s in sched if s['t'] <= t]; S = el[-1] if el else sched[0]
    cut = S is not prevS; want, aim = shot(S, t)
    if cut or cam is None: cam = want
    else: kk = 1 - math.exp(-0.05 / S.get('tau', 0.5)); cam = [c + (w_ - c) * kk for c, w_ in zip(cam, want)]
    rows.append((tick, cut, list(cam), aim, S)); prevS = S
keys = {}; yawU = None
for i, (tick, cut, cam, aim, S) in enumerate(rows):
    before_cut = i + 1 < len(rows) and rows[i + 1][1]
    if not (cut or before_cut or (tick - k_first) % STEP == 0 or i == len(rows) - 1): continue
    dx, dy, dz = aim[0] - cam[0], aim[1] - cam[1], aim[2] - cam[2]
    yaw = math.degrees(math.atan2(-dx, dz)); pitch = -math.degrees(math.atan2(dy, math.hypot(dx, dz)))
    if yawU is not None and not cut: yaw += 360 * round((yawU - yaw) / 360)   # no wrap-around spins inside a shot
    if S.get('maxrate') and yawU is not None and not cut:                      # turn no faster than maxrate deg per game second (video rate = this x speed)
        lim = S['maxrate'] * (tick - prev_tick) / 20; yaw = yawU + max(-lim, min(lim, yaw - yawU))
    yawU = yaw; prev_tick = tick
    keys[tick] = {"position": [round(c, 3) for c in cam], "yaw": round(yaw, 3), "pitch": round(pitch, 3), "roll": 0.0, "type": "camera",
                  "interpolation_type": "HOLD" if before_cut else "SMOOTH"}   # HOLD on the last tick of a shot = hard cut
state = {"replayVisuals": {"showChat": False, "showBossBar": False, "showTitleText": False, "showScoreboard": False, "showActionBar": False, "showHotbar": False,
    "renderBlocks": True, "renderEntities": True, "renderPlayers": '--noplayers' not in sys.argv, "renderParticles": True, "renderSky": True, "skyColour": [0.0, 1.0, 0.0],
    "renderNametags": False, "renderBeaconBeams": True, "overrideFog": False, "overrideFogStart": 0.0, "overrideFogEnd": 256.0, "overrideFogColour": False,
    "fogColour": [0.0, 1.0, 0.0], "overrideFov": True, "overrideFovAmount": fov, "overrideCameraShake": False, "cameraShakeSplitParams": False,
    "cameraShakeYFrequency": 1.0, "cameraShakeYAmplitude": 1.0, "cameraShakeXFrequency": 1.0, "cameraShakeXAmplitude": 1.0, "overrideRoll": False,
    "overrideRollAmount": 0.0, "overrideWeatherMode": "CLEAR", "overrideTimeOfDay": -1, "overrideNightVision": '--dark' not in sys.argv, "ruleOfThirdsGuide": False,
    "centerGuide": False, "cameraPath": False, "sizing": "KEEP_ASPECT_RATIO", "changeAspectRatio": "ASPECT_16_9", "disableServerResourcePack": False},
  "sceneLock": {}, "scenes": [{"name": "Scene 1", "keyframeTracks": [{"keyframeType": "CAMERA", "keyframesByTick": {str(k): v for k, v in sorted(keys.items())},
    "enabled": True, "customColour": 0}], "exportStartTicks": k_first, "exportEndTicks": k_last, "history": {"entries": [], "position": 0}}],
  "sceneIndex": 0, "zoomMin": 0.0, "zoomMax": 1.0, "usedByPaths": [d['replay']]}
p = f"{H}/mc/client/flashback/editor_states/{meta['uuid']}.json"; os.makedirs(os.path.dirname(p), exist_ok=True); json.dump(state, open(p, 'w'))
json.dump({"tick0": tick0, "start": k_first, "end": k_last, "uuid": meta['uuid'], "offset": off, "video_offset": (k_first - tick0) / 20,
           "frame_video_t": [round((tk(w) - k_first) / 20, 3) for w in tw]},   # video time of every log frame (for HUD / SFX sync)
          open(f'{H}/lab/watch/replay/{tag}.cam.json', 'w'))
print(f"{len(keys)} keyframes, ticks {k_first}..{k_last} of {meta['total_ticks']} -> {p}")
