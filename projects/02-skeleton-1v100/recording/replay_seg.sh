#!/bin/bash
# Export one SEGMENT of a recorded replay with its own camera, resolution and frame rate (Shorts, motion-blur sources).
# Usage: replay_seg.sh <src name> <tag> <schedule.json> <t0> <t1> [fps=60] [fov=70] [W=1080] [H=1920]      (t0, t1 = game seconds)
# t1 may run past the last log frame (to show the death animation after the episode ends).
# Output: watch/replay/seg/<tag>.mp4 and <tag>.seg.json {src, t0, t1, fps, tick0, tick1}. Fast-forward sources: fps = 60 * speed * samples.
set -e
SRC=$1; TAG=$2; SCHED=$3; T0=$4; T1=$5; FPS=${6:-60}; FOV=${7:-70}; W=${8:-1080}; HH=${9:-1920}; H=${BOTCAMP_WORK:?set BOTCAMP_WORK to the workspace folder (lab/, mc/, mc/client/ inside)}; R=$H/lab/watch/replay; mkdir -p $R/seg
python3 $H/lab/replay_cam.py $SRC $SCHED --fov $FOV --tag seg/$TAG ${CENTRE:+--centre $CENTRE} ${NOPLAYERS:+--noplayers} >/dev/null
read K0 K1 < <(python3 -c "
import json; c=json.load(open('$R/seg/$TAG.cam.json')); d=json.load(open('$R/$SRC.json')); v=c['frame_video_t']; import bisect; T=[x-d['tw'][0] for x in d['tw']] if len(d.get('tw',[]))==len(d['frames']) else [i*d['dt'] for i in range(len(d['frames']))]; f=lambda t: c['start']+round((v[min(len(v)-1,bisect.bisect_left(T,t))]+max(0.0,t-T[-1]))*20)   # wall-clock frame times (multi-arena runs <10 steps/s)
k0,k1=f($T0),f($T1); json.dump({'src':'$SRC','t0':$T0,'t1':$T1,'fps':$FPS,'tick0':k0,'tick1':k1,'sched':json.load(open('$SCHED')),'fov':$FOV},open('$R/seg/$TAG.seg.json','w')); print(k0,k1)")
EXP_W=$W EXP_H=$HH EXP_FPS=$FPS EXP_START=$K0 EXP_END=$K1 bash $H/lab/replay_export.sh $SRC $R/seg/$TAG.mp4 > $R/logs/seg_$TAG.log 2>&1 || { echo "FAILED $TAG"; tail -3 $R/logs/seg_$TAG.log; exit 1; }
GOT=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of csv=p=0 $R/seg/$TAG.mp4)
[ "$GOT" = "$W,$HH,$FPS/1" ] || { echo "FAILED $TAG: got $GOT, wanted $W,$HH,$FPS/1 (a field was mistyped)"; mv $R/seg/$TAG.mp4 $R/seg/$TAG.bad.mp4; exit 1; }   # xdotool sometimes drops digits
for s in open dialog typed progress; do [ -f $R/$SRC.export_$s.png ] && mv $R/$SRC.export_$s.png $R/logs/seg_${TAG}_$s.png; done
echo "$TAG ticks $K0-$K1 $(ffprobe -v error -show_entries format=duration:stream=width,height,r_frame_rate -of csv=p=0 $R/seg/$TAG.mp4 | tr '\n' ' ')"
