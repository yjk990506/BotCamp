#!/bin/bash
# Start the filming client (Minecraft Java 1.21.4 + Fabric, via portablemc) on a hidden virtual screen (Xvfb) and join the local
# server as a spectator for cam.js. Needs your own Minecraft account (log in once: portablemc login <email>).
# Usage: launch_client.sh <account> [WxH=1080x1920] [display=:99] [server port=25566]
# Stop: kill the PIDs it prints.
ACC=$1; RES=${2:-1080x1920}; DSP=${3:-:99}; PORT=${4:-25566}; MCDIR=${MC_CLIENT_DIR:-$PWD/client}
[ -z "$ACC" ] && { echo "usage: $0 <account> [WxH] [display] [port]"; exit 1; }
mkdir -p "$MCDIR"
if ! pgrep -f "^Xvfb $DSP " >/dev/null; then
  Xvfb $DSP -screen 0 ${RES}x24 -nolisten tcp >/tmp/xvfb${DSP#:}.log 2>&1 &
  echo "xvfb $!"; sleep 1
fi
DISPLAY=$DSP nohup python3 -m portablemc start fabric:1.21.4 --mc-dir "$MCDIR" \
  -a -u "$ACC" --resolution $RES --join-server localhost --join-server-port $PORT >"$MCDIR/client.log" 2>&1 &
echo "client $!"
