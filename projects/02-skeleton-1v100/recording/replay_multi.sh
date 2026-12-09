#!/bin/bash
# Record K arenas at once into ONE Flashback replay (client watching from above), then tag every finished game's
# log with the replay path and kick time so replay_cam.py / replay_seg.sh can export any game with --centre <its arena>.
# Usage: replay_multi.sh <ckpt.pt> <session> <minutes> [K=5]
set -e
POL=$1; SES=$2; MIN=$3; K=${4:-5}; H=${BOTCAMP_WORK:?set BOTCAMP_WORK to the workspace folder (lab/, mc/, mc/client/ inside)}; ACC=${MC_ACCOUNT:?set MC_ACCOUNT to the filming client account name}; OUT=$H/lab/watch/replay; C=$H/mc/client; mkdir -p $OUT/logs
for p in $(pgrep -f "java.*$ACC"); do kill $p; done; sleep 3
(cd $C && ./launch.sh 1920x1080 :98 >/dev/null)
for i in $(seq 60); do sleep 3; (cd $H/mc && timeout 8 node rcon.js 25576 list 2>/dev/null | grep -q $ACC) && break; done
sleep 12
CX=$((3000 + 30 * (K - 1)))
# The server only sends a skeleton to clients within 128 blocks (horizontal), so the recorder above CX must reach every arena's far
# wall: arenas sit 60 apart, half-width 12.7 -> farthest point 30*(K-1)+12.7. With K=5 that is 132.7, and the outer strips of the two end arenas were never recorded.
MAXD=$((30 * (K - 1) + 13)); [ $MAXD -le 120 ] || { echo "K=$K: far wall $MAXD blocks from the recorder (> 120, skeletons there would not be recorded)"; exit 1; }
echo "[{\"t\": 0, \"mode\": \"wide\", \"dist\": 4, \"h\": 45, \"spin\": 0, \"yaw0\": 0}]" > $OUT/logs/${SES}_cam.json
(cd $H/mc && CAM_SPEED=1 CAM_ARENA_X=$CX CAM_VIEWER=$ACC CAM_TARGET=Bot01 exec node cam.js $OUT/logs/${SES}_cam.json $((MIN * 60 + 600)) >/dev/null 2>&1) & CAM=$!
(sleep 90; for i in $(seq 1 $K); do (cd $H/mc && node rcon.js 25576 "team join notag Bot0$i" >/dev/null 2>&1); done) &
sleep 3
cd $H/lab && $H/.venv-rl/bin/python skel_record_multi.py "$POL" $SES $MIN --envs $K 2>&1 | grep -vi deprecat | tee $OUT/logs/${SES}_games.log | tail -1
sleep 2; kill $CAM 2>/dev/null || true
TK=$(date +%s.%N); (cd $H/mc && node rcon.js 25576 "kick $ACC" >/dev/null)
# wait for the NEW replay zip (a 30-min save can take >15 s, and picking too early grabs the previous zip), and until its size stops growing
Z=""; for i in $(seq 120); do sleep 5; N=$(find $C/flashback/replays -name '*.zip' -newermt "@${TK%.*}" | head -1); [ -n "$N" ] && { s1=$(stat -c %s "$N"); sleep 5; [ "$s1" = "$(stat -c %s "$N")" ] && { Z=$N; break; }; }; done
[ -z "$Z" ] && { echo "no new replay for $SES"; exit 1; }; cp "$Z" $OUT/$SES.zip
python3 -c "
import json, glob
for p in glob.glob('$OUT/${SES}_a*_e*.json'):
    d = json.load(open(p)); d['t_kick'] = $TK; d['replay'] = '$Z'; json.dump(d, open(p, 'w'))
print('replay', '$Z')"
for p in $(pgrep -f "java.*$ACC"); do kill $p; done
