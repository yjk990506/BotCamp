"""Turn a game recorded in the grid copy (record_games.py output) into a Minecraft replay timeline: the same cells, the same colours, the same moves.
Writes <name>.build.txt (RCON commands that set this game's magma tiles), <name>.anim.json (commands per game tick, sound cues, the colour/move
events for the on-screen HUD), <name>.keys.json (a follow camera for the Flashback replay editor) and <name>.meta.json (event times).
usage: python replay_timeline.py <games.json> <game index> <name> [--moves N] [--step 0.8] [--fast]
then:  node play_timeline.js <name>.build.txt   and   node play_timeline.js <name>.anim.json   (server running, RCON_PASSWORD set, players Blind and Guide online: node puppets.js)
World layout: the 7 x 12 course has its first row at z0 + 1 and its centre column at cx; floor top at y 66. Grid cell (x 0..6, z -1..12) -> world
(cx - (x - 3), z0 + 1 + z); grid x+1 is the world's -x, which is screen-right for a camera behind BLIND. The plain floor tiles are copied from
the block at (cx, 66, z0 + 13) (the goal row). BLIND respawns at a spawn point out of shot (SPAWN). Change these to fit your world."""
import json, math, sys
cx, z0, Y = 6864, 6768, 67; SPAWN = (6900, 70, 6740)
OW = "execute in minecraft:overworld run "
WX = lambda x: cx - (x - 3) + 0.5; WZ = lambda z: z0 + 1 + z + 0.5
COL = {1: "light_blue", 2: "lime", 3: "blue", 4: "magenta", 5: "yellow"}
TEAM = {1: "aqua", 2: "green", 3: "blue", 4: "light_purple", 5: "yellow"}
RGB = {1: (0.35, 0.75, 1.0), 2: (0.5, 1.0, 0.2), 3: (0.25, 0.35, 1.0), 4: (1.0, 0.35, 0.95), 5: (1.0, 0.9, 0.2)}
MV = [(0, 0), (0, 1), (0, -1), (-1, 0), (1, 0)]   # stay, forward, back, x-1, x+1 (sim)
HUDMOVE = {0: "stay", 1: "up", 2: "down", 3: "left", 4: "right"}   # sim x+1 = world -x = screen right for a camera behind BLIND
GO = (1.3, -0.8, 1.1)   # ghost offset from BLIND (world x, z, y): behind on BLIND's left
def real(g): return [s for s in g["steps"] if not s.get("reset")]

def clip(name, src, gi, nsteps=None, step=0.8, tail=2.0, intro=1.2, fast=False, wide=False):
    FD = (0.5, 0.25, 0.3) if fast else (1.2, 1.4, 0.8)   # lava hold before kill, kill->back at start, wait at start
    g = json.load(open(src))["games"][gi]; M = g["mines"]; st = real(g)[:nsteps] if nsteps else real(g)
    B = [OW + f"forceload add {cx-12} {z0-8} {cx+12} {z0+16}", "gamerule doDaylightCycle false", "gamerule doFireTick false", "gamerule doMobSpawning false",
         "gamerule doImmediateRespawn true", "gamerule showDeathMessages false", "weather clear", "time set 13200", "kill @e[tag=sig]", "gamemode creative Guide",
         "effect clear Guide", "effect give Guide glowing infinite 0 true", "team modify ghost color white", "gamemode adventure Blind",
         *[c for k, v in TEAM.items() for c in (f"team add g{k}", f"team modify g{k} color {v}", f"team modify g{k} nametagVisibility never", f"team modify g{k} collisionRule never")], "team join ghost Guide",
         "effect give Blind saturation infinite 0 true", OW + f"setblock {SPAWN[0]} {SPAWN[1]-1} {SPAWN[2]} glass", OW + f"setblock {SPAWN[0]} {SPAWN[1]} {SPAWN[2]} water", OW + f"spawnpoint Blind {SPAWN[0]} {SPAWN[1]} {SPAWN[2]}"]
    for z in range(12):
        for x in range(7):
            B.append(OW + (f"setblock {cx-(x-3)} 66 {z0+1+z} magma_block" if M[z][x] else f"clone {cx} 66 {z0+13} {cx} 66 {z0+13} {cx-(x-3)} 66 {z0+1+z}"))
    B += [OW + f"tp Blind {WX(3)} {Y} {WZ(-1)} 0 0", OW + f"tp Guide {WX(3)+GO[0]:.2f} {Y+GO[2]:.2f} {WZ(-1)+GO[1]:.2f} 0 15"]
    # timeline
    est = intro + len(st) * step + sum(s["boom"] for s in st) * 3.6 + tail + 3
    T = [[] for _ in range(int(est * 20) + 40)]; snd = []; hud = []; meta = dict(steps=[], booms=[], respawns=[], win=None)
    at = lambda s: T[min(len(T) - 1, int(round(s * 20)))]
    pos = [WX(3), WZ(-1)]; traj = []; cam = []
    def put(t, x, z, y=Y, pitch=0, yaw=0):
        at(t).append(OW + f"tp Blind {x:.3f} {y:.2f} {z:.3f} {yaw} {pitch}"); cam.append((t, x, z))
        at(t).append(OW + f"tp Guide {x+GO[0]:.3f} {Y+GO[2]:.2f} {z+GO[1]:.3f} 0 15"); traj.append((t, x, z))
    for k in range(int(intro * 20)): put(k / 20, *pos)
    for k in range(0, int(est * 20), 3): at(k / 20).append("execute at Guide run particle minecraft:soul ~ ~0.6 ~ 0.35 0.5 0.35 0.01 1 force")
    t = intro; cell = [3, -1]
    for i, s in enumerate(st):
        c = s["seen"]; m = s["move"]
        if c:
            snd.append([t, "sig"])
            for j in ((0,) if fast else range(0, 6, 2)):   # colour burst around GHOST (a team glow colour does not survive a Flashback replay)
                at(t + j / 20).append(OW + f"particle minecraft:dust{{color:[{RGB[c][0]},{RGB[c][1]},{RGB[c][2]}],scale:1.6}} {pos[0]+GO[0]:.2f} {Y+GO[2]+1.0:.2f} {pos[1]+GO[1]:.2f} 0.35 0.6 0.35 0 14 force")
            r, gg, b = RGB[c]; gx, gy, gz = pos[0] + GO[0], Y + GO[2] + 1.4, pos[1] + GO[1]; bx, by, bz = pos[0], Y + 2.0, pos[1]
            for j in (() if fast else range(0, 8, 2)):   # beam GHOST -> BLIND (left out in the sped-up montage: it lingers into the next step)
                for q in range(10):
                    u = (q + j / 4) / 12
                    at(t + j / 20).append(OW + f"particle minecraft:dust{{color:[{r},{gg},{b}],scale:1.0}} {gx+(bx-gx)*u:.2f} {gy+(by-gy)*u:.2f} {gz+(bz-gz)*u:.2f} 0.03 0.03 0.03 0 1 force")
        dx, dz = MV[m]; raw = [cell[0] + dx, cell[1] + dz]
        tw = t + (0.08 if fast else 0.3); n = 4 if fast else 7
        hud.append(dict(t=round(t, 3), c=c, tw=round(tw, 3), m=HUDMOVE[m], tamper=bool(s.get("tamper"))))
        meta["steps"].append(dict(i=i, t=round(t, 3), tw=round(tw, 3), c=c, m=m, boom=bool(s["boom"]), win=bool(s["win"]), tamper=s.get("tamper", False), row=raw[1]))
        tx, tz = WX(raw[0]), WZ(raw[1])
        if m == 0:   # wait: a small look around
            for k in range(int(step * 20)):
                tt = t + k / 20; yaw = 22 * math.sin(math.pi * min(1, max(0, (tt - tw) / 0.5)))
                at(tt).append(OW + f"tp Blind {pos[0]:.3f} {Y} {pos[1]:.3f} {yaw:.1f} 0"); traj.append((tt, *pos))
            t += step; continue
        for k in range(int(step * 20)):
            tt = t + k / 20; u = min(1, max(0, (tt - tw) / (n / 20))); u = u * u * (3 - 2 * u)
            put(tt, pos[0] + (tx - pos[0]) * u, pos[1] + (tz - pos[1]) * u)
        snd.append([tw + 0.2, "step"])
        if s["boom"]:
            tb = tw + n / 20; meta["booms"].append(round(tb, 3)); wx, wz = int(math.floor(tx)), int(math.floor(tz))
            mine = 0 <= raw[0] < 7 and 0 <= raw[1] < 12 and M[raw[1]][raw[0]]
            if mine:
                at(tb).append(OW + f"setblock {wx} 66 {wz} lava")
                at(tb).append(OW + f'particle minecraft:block{{block_state:"minecraft:magma_block"}} {tx:.2f} 66.9 {tz:.2f} 0.3 0.1 0.3 0.4 90 force'); snd += [[tb, "crack"]]
            at(tb).append(OW + f"particle minecraft:lava {tx:.2f} 66.9 {tz:.2f} 0.3 0.1 0.3 1 30 force"); snd += [[tb, "fizz"], [tb + 0.05, "lavapop"]]
            for k, yy in enumerate([67.0, 66.8, 66.4, 65.9, 65.5, 65.25, 65.1, 65.0]): put(tb + k / 20, tx, tz, yy, min(30, 4 * k))
            for k in range(8, int(FD[0] * 20)): put(tb + k / 20, tx, tz, 65.0, 30)
            for k in range(0, 22, 2): at(tb + 0.1 + k / 20).append(OW + f"particle minecraft:flame {tx:.2f} 66.9 {tz:.2f} 0.3 0.4 0.3 0.02 12 force")
            for k in range(0, 10, 3): at(tb + 0.1 + k / 20).append(OW + f"particle minecraft:large_smoke {tx:.2f} 67.2 {tz:.2f} 0.2 0.3 0.2 0.02 3 force")
            snd += [[tb + 0.15, "hurt"]] + ([] if fast else [[tb + 0.5, "hurt"], [tb + 0.85, "hurt"], [tb + 0.1, "fire"]])
            tk = tb + FD[0]; at(tk).append("kill Blind")
            for k in range(int(tk * 20), int((tk + (0.2 if fast else 1.0)) * 20)): cam.append((k / 20, tx, tz))
            # BLIND respawns out of shot in a water block (SPAWN), which also puts the fire out
            tr = tk + FD[1]; meta["respawns"].append(round(tr, 3))
            if mine: at(tr).append(OW + f"setblock {wx} 66 {wz} magma_block")
            at(tr).append("team join ghost Guide")
            pos = [WX(3), WZ(-1)]; cell = [3, -1]
            for k in range(int(FD[2] * 20)): put(tr + k / 20, *pos)
            t = tr + FD[2]; continue
        pos = [tx, tz]; cell = raw; t += step
        if s["win"]:
            meta["win"] = round(tw + n / 20, 3); at(t).append("team join ghost Guide")
            for k in range(int(1.6 * 20)):
                tt = t + k / 20; u = min(1, k / 14); put(tt, tx, tz + 1.5 * u * (2 - u))
            at(t + 0.4).append(OW + f"particle minecraft:happy_villager {tx:.2f} {Y+1} {tz+1.5:.2f} 0.7 0.7 0.7 0 50 force"); snd.append([t + 0.3, "win"])
            pos = [tx, tz + 1.5]; t += 1.6; break
    dur = t + tail
    for k in range(int(t * 20), int(dur * 20)): put(k / 20, *pos)
    T = T[:int(dur * 20) + 1]
    json.dump({"ticks": T, "labels": [], "snd": snd, "dur": round(dur, 2), "brk": [0, 1], "hud": hud}, open(f"{name}.anim.json", "w"))
    meta["dur"] = round(dur, 2); json.dump(meta, open(f"{name}.meta.json", "w"))
    open(f"{name}.build.txt", "w").write("\n".join(B) + "\n"); open(f"{name}.cam", "w").write(f"{cx}.5 75 {z0-8} 0 30")
    # follow camera: BLIND's position per tick (held at the lava spot for 1 s after a death, then gliding back), then a +-0.6 s moving average
    nt = int(dur * 20) + 1; P = [None] * nt
    for (q, x, z) in cam:
        k = int(round(q * 20))
        if 0 <= k < nt: P[k] = (x, z)
    last = P[0] or (WX(3), WZ(-1))
    for k in range(nt):   # gaps (the glide after a death): ease from the last known to the next known point
        if P[k] is None:
            j2 = next((m for m in range(k, nt) if P[m] is not None), None)
            if j2 is None: P[k] = last; continue
            a0 = k - 1; u = 1 / (j2 - a0); u = u * u * (3 - 2 * u); P[k] = (last[0] + (P[j2][0] - last[0]) * u, last[1] + (P[j2][1] - last[1]) * u)
        last = P[k]
    W = 12; Q = [(sum(P[m][0] for m in range(max(0, k - W), min(nt, k + W + 1))) / (min(nt, k + W + 1) - max(0, k - W)),
              sum(P[m][1] for m in range(max(0, k - W), min(nt, k + W + 1))) / (min(nt, k + W + 1) - max(0, k - W))) for k in range(nt)]
    keys = []
    for k in range(0, nt, 5):
        x, z = Q[k]
        if wide: keys.append([round(k / 20, 3), [cx + 0.5 - 4.0, Y + 13.0, z0 - 7.0], [cx + 0.5, Y, z0 + 6.0]])
        else: keys.append([round(k / 20, 3), [x - 3.0, Y + 4.4, z - 6.0], [x + 0.3, Y + 0.5, z + 2.6]])
    json.dump(keys, open(f"{name}.keys.json", "w"))
    print(f"{name}: {len(st)} steps, {len(meta['booms'])} deaths, win {meta['win']}, {dur:.1f} s")

if __name__ == "__main__":
    a = sys.argv[1:]; kw = {}
    if "--moves" in a: kw["nsteps"] = int(a[a.index("--moves") + 1])
    if "--step" in a: kw["step"] = float(a[a.index("--step") + 1])
    if "--fast" in a: kw.update(step=0.45, tail=1.5, intro=1.0, fast=True)
    clip(a[2], a[0], int(a[1]), **kw)
