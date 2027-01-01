#!/bin/bash
# The small trial of tonight's trainer on the processor, as agreed with 3d8652f0: begins at 07:25Z, only with 45% of memory free, looks again every 2 minutes, latest start 07:50Z, 7 minutes at most. Output: dry7.log
cd "$(dirname "$0")"; . ./env.sh; at() { date -j -u -f "%Y-%m-%d %H:%M:%S" "$(date -u +%F) $1:00" +%s; }; FROM=$(at 07:25); LAST=$(at 07:50)
free() { memory_pressure | tail -1 | sed -E 's/.*: ([0-9]+)%.*/\1/'; }
while [ $(date +%s) -lt $FROM ]; do sleep 2; done
until [ "$(free)" -ge 45 ]; do say "only $(free)% free"; sleep 120; [ $(date +%s) -gt $LAST ] && { say "too late: NOT STARTED"; exit 1; }; done
say "begins with $(free)% free"
export NEAR="early-turns-round8.pkl near-round6.pkl shut-turns-round8.pkl" MORE_TURNS=turns-round8.pkl SMALL="round6-list.json list-turns-round8.json" PUSH=push-new.pt PUSH_GROUPS="$(cat push-groups-push-new.json)" FRESH=fresh-dry.pt LEAVE_OUT=leave-out-stored.json SEED=17 HOLD=.5 SMALLS=1 CLOSINGS=1 FASTS=1 NEARS=1 EARLYS=1 MIDDLES=2 PUSHES=1 FRESHES=1
bash dry_run2.sh > dry7.log 2>&1
grep -v -e objc -e jitc -e WARN dry7.log | tail -n +11 | cut -c1-3000; date -u
