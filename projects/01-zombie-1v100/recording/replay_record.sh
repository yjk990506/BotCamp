#!/bin/bash
# Record one episode as a Flashback REPLAY (not a screen capture): real Minecraft, normal speed, camera chosen afterwards.
# The hidden client (mc/client/launch.sh, Flashback auto-record on join) is restarted, the episode is played on the demo server,
# then the client is kicked so the replay is saved (mc/client/flashback/replays/*.zip).
# Usage: replay_record.sh <policy.pt> <name> [game_seconds=60]
# Output: watch/replay/<name>.json (episode log + replay path + t_kick for tick sync), watch/replay/<name>.zip (the replay)
set -e
POL=$1; NAME=$2; SECS=${3:-60}; H=${BOTCAMP_WORK:?set BOTCAMP_WORK to the workspace folder (lab/, mc/, mc/client/ inside)}; ACC=${MC_ACCOUNT:?set MC_ACCOUNT to the filming client account name}; OUT=$H/lab/watch/replay; C=$H/mc/client; mkdir -p $OUT
for p in $(pgrep -f "java.*$ACC"); do kill $p; done; for p in $(pgrep -f "portablemc.*fabric:1.21.4"); do kill $p; done; sleep 4
(cd $C && ./launch.sh 1920x1080 :98 >/dev/null)
for i in $(seq 60); do sleep 3; (cd $H/mc && timeout 8 node rcon.js 25576 list 2>/dev/null | grep -q $ACC) && break; done
sleep 12   # world loaded, recording running
(cd $H/mc && CAM_SPEED=1 exec node cam.js wide 3600 >/dev/null 2>&1) & CAM=$!
sleep 3
cd $H/lab && $H/.venv-rl/bin/python zombie_record.py "$POL" $OUT/$NAME.json $SECS --name Unit01 --speed 1 | tail -1
sleep 2; kill $CAM 2>/dev/null || true
TK=$(date +%s.%N); (cd $H/mc && node rcon.js 25576 "kick $ACC" >/dev/null)
sleep 12; Z=$(ls -t $C/flashback/replays/*.zip | head -1); cp "$Z" $OUT/$NAME.zip
python3 -c "import json; p='$OUT/$NAME.json'; d=json.load(open(p)); d['t_kick']=$TK; d['replay']='$Z'; json.dump(d,open(p,'w')); print('replay', '$Z')"
