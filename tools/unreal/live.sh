#!/bin/bash
# live.sh MINUTES [more options for vehicle-sim-live]: the simulator with Unreal's pictures.
# Closes Unreal when the simulator ends. The Mac does not go to sleep meanwhile.
W=~/webots-bench; P=$W/unreal/Munich; minutes=$1; shift
rm -f "$P/Saved/stop-follow"
"$P/Scripts/ue.sh" follow "-ExecCmds=py $P/Scripts/follow.py" -RenderOffscreen &
cd "$W/unreal-src" || exit 1
caffeinate -i uv run --offline vehicle-sim-live --minutes "$minutes" --vehicles 20 --unreal "$@" > "$W/unreal-test/live.log" 2>&1
touch "$P/Saved/stop-follow"
wait
