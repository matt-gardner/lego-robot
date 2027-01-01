#!/bin/bash
# usage: until.sh HH:MM:SS COMMAND...   Runs COMMAND in a process group of its own and ends all of it at HH:MM:SS UTC (the next time the clock shows that). Killing this script ends it too.
end=$(date -u -d "$(date -u +%F) $1" +%s); [ $end -le $(date -u +%s) ] && end=$((end + 86400)); shift
setsid "$@" &
group=$!
stop() { kill -TERM -- -$group 2>/dev/null; sleep 3; kill -KILL -- -$group 2>/dev/null; echo "$(date -u) STOPPED, left over: $(ps -eo pgid | grep -cw $group)"; exit; }
trap stop TERM INT
while kill -0 $group 2>/dev/null; do [ $(date -u +%s) -ge $end ] && stop; sleep 2; done
echo "$(date -u) ENDED BY ITSELF"
