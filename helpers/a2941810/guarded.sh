#!/bin/bash
# One command on the processor within a limit of memory and time. usage: guarded.sh GB SECONDS COMMAND...
LIMIT=$1; END=$(($(date +%s) + $2)); shift 2; MOST=0; set -m; nice -n 19 "$@" & J=$!; set +m
while kill -0 $J 2>/dev/null; do sleep .5; KB=$(ps -axo pgid=,rss= | awk -v g=$J '$1==g{s+=$2}END{print s+0}'); [ "$KB" -gt "$MOST" ] && MOST=$KB
  [ "$KB" -gt $((LIMIT * 1000000)) ] || [ $(date +%s) -ge $END ] && { kill -KILL -$J; echo "STOPPED at $((KB / 1000)) MB"; break; }; done; wait $J 2>/dev/null; echo "ended with $?, most memory $((MOST / 1000)) MB"
