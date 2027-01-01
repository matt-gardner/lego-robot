#!/bin/bash
# build6.sh within 3d8652f0's limits: everything of it together at most 6 GB, over by 14:39 local time.
cd "$(dirname "$0")"; . ./env.sh; END=$(date -j -f "%Y-%m-%d %H:%M" "$(date +%F) 14:39" +%s); MOST=0; COUNT=0
set -m; nice -n 19 bash build6.sh > build6.log 2>&1 & J=$!; set +m
while kill -0 $J 2>/dev/null; do sleep 1
  read -r KB N < <(ps -axo pgid=,rss= | awk -v g=$J '$1==g{s+=$2;n++}END{print s+0,n+0}'); [ "$KB" -gt "$MOST" ] && MOST=$KB; [ "$N" -gt "$COUNT" ] && COUNT=$N; WHY=
  [ "$KB" -gt 6000000 ] && WHY="memory $KB KB"; [ $(date +%s) -ge $END ] && WHY="time"
  [ -n "$WHY" ] && { kill -TERM -$J; sleep 2; kill -KILL -$J 2>/dev/null; say "STOPPED: $WHY"; break; }; done
say "OVER, most memory $((MOST / 1000)) MB, most processes with the shells $COUNT"
