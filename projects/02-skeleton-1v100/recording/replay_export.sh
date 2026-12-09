#!/bin/bash
# Export a Flashback replay to video with the camera written by replay_cam.py (GUI driven with xdotool on the hidden screen :98).
# Restarts the client (it auto-joins the demo server), kicks it to reach the menus, opens the replay by typing its name into the
# replay list's search box (the list is sorted by date, so nothing has to be renamed).
# Usage: replay_export.sh <name> [out.mp4]     needs watch/replay/<name>.json (replay path) and <name>.cam.json (start/end ticks)
# 1080p60 H.264 by default (about 9 rendered frames/s on WSL software rendering). One export at a time.
# Optional env: EXP_W, EXP_H (export resolution, e.g. 1080 1920 for vertical), EXP_FPS (e.g. 240 for motion-blur source),
#               EXP_START, EXP_END (tick range; default = whole episode from <name>.cam.json)
set -e
NAME=$1; H=${BOTCAMP_WORK:?set BOTCAMP_WORK to the workspace folder (lab/, mc/, mc/client/ inside)}; ACC=${MC_ACCOUNT:?set MC_ACCOUNT to the filming client account name}; R=$H/lab/watch/replay; OUT=${2:-$R/$NAME.mp4}; export DISPLAY=:98
read START END ZIP < <(python3 -c "import json; c=json.load(open('$R/$NAME.cam.json')); d=json.load(open('$R/$NAME.json')); print(c['start'], c['end'], d['replay'].split('/')[-1])")
START=${EXP_START:-$START}; END=${EXP_END:-$END}; EW=${EXP_W:-1920}; EH=${EXP_H:-1080}; EF=${EXP_FPS:-60}
clk() { xdotool mousemove $1 $2; sleep 0.6; xdotool mousedown 1; sleep 0.25; xdotool mouseup 1; sleep ${3:-1.5}; }
field() { xdotool mousemove $1 $2; sleep 0.5; xdotool mousedown 1; sleep 0.15; xdotool mouseup 1; sleep 0.5; xdotool key End; sleep 0.15; for i in 1 2 3 4 5 6 7 8 9 10 11 12; do xdotool key BackSpace; sleep 0.06; done; sleep 0.2; xdotool type --delay 120 "$3"; sleep 0.4; xdotool key Tab; sleep 0.6; }   # clear with BackSpace: ctrl+a sometimes did not select (10801080 crashed the client)
shot() { ffmpeg -v error -y -f x11grab -video_size 1920x1080 -i :98 -frames:v 1 -vf scale=960:-1 $R/$NAME.export_$1.png; }
for p in $(pgrep -f "java.*$ACC"); do kill $p; done; for p in $(pgrep -f "portablemc.*fabric:1.21.4"); do kill $p; done; sleep 4
# Flashback remembers the export options in its config; set Record Audio / Stereo there (no clicking). With audio on the dialog is
# 72 px taller and centred, so every row sits 36 px higher.
python3 - "${EXP_AUDIO:+1}" <<'PY'
import json, sys, os
p = os.path.join(os.environ["BOTCAMP_WORK"], "mc/client/config/flashback/flashback.json"); d = json.load(open(p)); on = sys.argv[1] == "1"
for k, v in d.items():
    if isinstance(v, dict) and "recordAudio" in v: v["recordAudio"] = on; v["stereoAudio"] = on; v.update(resetRng=False, ssaa=False, noGui=False, audioCodec="AAC")
json.dump(d, open(p, "w"), indent=2)
PY
if [ -n "$EXP_AUDIO" ]; then DY=36; else DY=0; fi
(cd $H/mc/client && ./launch.sh 1920x1080 :98 >/dev/null)
for i in $(seq 60); do sleep 3; (cd $H/mc && timeout 8 node rcon.js 25576 list 2>/dev/null | grep -q $ACC) && break; done
sleep 10; (cd $H/mc && node rcon.js 25576 "kick $ACC" >/dev/null); sleep 8
clk 960 626; clk 1310 1018; clk 1302 622 3                    # Back to Server List -> Back -> replay button on the title screen
clk 760 96 0.5; xdotool type --delay 40 "${ZIP%.zip}"; sleep 1.5   # search box: only this replay stays in the list
clk 800 300; clk 730 952 30; shot open                        # select it -> Open Replay (wait for load)
clk 22 11 2; clk 52 37 3; shot dialog                         # File -> Export Video
field 840 $((414-DY)) $EW; field 976 $((414-DY)) $EH; field 840 $((440-DY)) $START; field 976 $((440-DY)) $END; field 840 $((466-DY)) $EF; shot typed
clk 868 $((704 + DY)) 7                                    # Start Export -> GTK save dialog on :98
xwininfo -root -tree | grep -q "Save File" || { shot fail; echo "no save dialog"; exit 1; }
rm -f "$OUT"; xdotool mousemove 600 26; xdotool click 1; sleep 0.3; xdotool key ctrl+a; xdotool type --delay 30 "$OUT"; sleep 0.5; xdotool key Return
sleep 20; shot progress
for i in $(seq 2400); do sleep 3; [ -f "$OUT" ] && ffprobe -v error "$OUT" >/dev/null 2>&1 && break; pgrep -f "java.*$ACC" >/dev/null || { echo "client died during export"; exit 1; }; done
sleep 3; for p in $(pgrep -f "java.*$ACC"); do kill $p; done; for p in $(pgrep -f "portablemc.*fabric:1.21.4"); do kill $p; done   # idle client eats the CPU
ls -la "$OUT"
