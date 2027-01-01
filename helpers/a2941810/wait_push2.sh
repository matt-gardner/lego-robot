#!/bin/bash
# Waits for 05e6eddd's three folders (until 08:36Z), then builds push-2 from those that are closed. CPU, ~1.4 GB, ~2 minutes.
cd "$(dirname "$0")"; . ./env.sh; O=other-commands; LAST=$(date -j -u -f "%Y-%m-%d %H:%M:%S" "$(date -u +%F) 08:36:00" +%s)
until [ -e "$LEGO_PLANNER/$O/push-goals-2/CLOSED" ] && [ -e "$LEGO_PLANNER/$O/push-goals-2-grasps/CLOSED" ] && [ -e "$LEGO_PLANNER/$O/above-1/CLOSED" ]; do [ $(date +%s) -ge $LAST ] && { say "not waiting any longer"; break; }; sleep 3; done
nice -n 19 bash build_push.sh push-2 $O/push-goals-2 $O/push-goals-2-grasps $O/above-1 > build-push-2.log 2>&1; grep -v -e objc -e jitc build-push-2.log | tail -12 | cut -c1-300
