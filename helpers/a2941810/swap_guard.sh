#!/bin/bash
# Ends the helpers' work beside a training when the Mac's swap passes LIMIT MB: creates the empty file STOP. usage: swap_guard.sh LIMIT STOP UNTIL(HH:MM UTC)
LIMIT=$1; STOP=$2; UNTIL=$3; MOST=0
while [ "$(date -u +%H:%M)" \< "$UNTIL" ]; do
  USED=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/'); [ "$USED" -gt "$MOST" ] && MOST=$USED && echo "$(date -u +%T) swap $USED MB"
  if [ "$USED" -ge "$LIMIT" ]; then : > "$STOP"; echo "$(date -u +%T) STOPPED at $USED MB"; exit; fi
  sleep 5
done
echo "$(date -u +%T) END, most $MOST MB"
