#!/bin/bash
# The render job beside the Gallery's training, within 3d8652f0's limits (10:45Z): starts 10:50Z; ends at +300 MB swap, under 15% free memory, over 8 GB after the loading, or at mix-windows/STOP.
cd "$(dirname "$0")"; . ./env.sh; STOP=mix-windows/STOP; rm -f "$STOP"

swap() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/'; }
FIRST=$(swap); say "starts, swap $FIRST MB"; BEGIN=$(date +%s)
RENDERERS=3 nice -n 19 "$PY" -W ignore dump_light.py mix-dump mix-windows 625 > dump-mix.log 2>&1 & JOB=$!
own() { echo "$JOB"; for p in $(pgrep -P "$JOB"); do echo "$p"; pgrep -P "$p"; done; }
MOST=0; LEAST=100
while kill -0 "$JOB" 2>/dev/null; do
  sleep 3; NOW=$(swap); FREE=$(memory_pressure | tail -1 | sed -E 's/.*: ([0-9]+)%.*/\1/'); LIST=$(own); GB=$(ps -o rss= -p "$(echo $LIST | tr ' ' ',')" | awk '{s+=$1} END {printf "%d", s/1e5}')
  [ "$GB" -gt "$MOST" ] && MOST=$GB; [ "$FREE" -lt "$LEAST" ] && LEAST=$FREE; AGE=$(($(date +%s) - BEGIN)); WHY=
  [ "$NOW" -ge $((FIRST + 300)) ] && WHY="swap $NOW MB"; [ "$FREE" -lt 25 ] && WHY="free memory $FREE%"; [ "$GB" -ge ${MOST_GB:-110} ] && WHY="own memory $GB tenths of a GB"; [ -e "$STOP" ] && WHY="stop asked"
  [ $((AGE / 60 % 5)) = 0 ] && [ $((AGE % 60)) -lt 4 ] && say "memory $GB tenths of a GB, free $FREE%, swap $NOW MB"
  if [ -n "$WHY" ]; then say "STOPPED: $WHY"; kill $LIST 2>/dev/null; sleep 2; kill -9 $LIST 2>/dev/null; break; fi
done
wait "$JOB" 2>/dev/null; say "ENDED, most memory $MOST tenths of a GB, least free $LEAST%, files $(ls mix-windows | grep -c '^[0-9].*pt$')"
