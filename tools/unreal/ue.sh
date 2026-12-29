#!/bin/bash
# ue.sh LOG ARGS...: runs Unreal on this project, notes its peak memory, and stops it if the disk gets low.
P=~/webots-bench/unreal/Munich
log=$1; shift
"/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" "$P/Munich.uproject" "$@" -unattended -nosplash -stdout -FullStdOutLogOutput > "$P/$log.log" 2>&1 < /dev/null &
ue=$!; peak=0; start=$(date +%s)
while kill -0 $ue 2>/dev/null; do
  rss=$(ps -o rss= -p $ue | tr -d ' '); [ "${rss:-0}" -gt $peak ] && peak=$rss
  free=$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')
  [ "$free" -lt 6 ] && { echo "STOPPED: only $free GB free"; kill $ue; }
  sleep 2
done
wait $ue; echo "exit $? after $(( $(date +%s)-start )) s, peak memory $((peak/1024)) MB, $free GB free" | tee -a "$P/$log.log"
