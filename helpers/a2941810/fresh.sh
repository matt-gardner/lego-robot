#!/bin/bash
# The fresh from-rest measure: 90 grasps on 30 crowded piles that are NEVER taught (results/fresh-crowded-30.txt; 21f1f7ff, Dec 31). Each weights once. usage: fresh.sh SERVER WEIGHTS TAG [PID to wait for]
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER/other-commands"; R=fresh-$3
[ -n "$4" ] && while kill -0 "$4" 2>/dev/null; do sleep 2; done
unset ROWS THROUGH SEED STARTS NAME AHEAD KEEP EACH WEIGHTS HEAD
mkdir -p "$P/$R"; sed 's/"fresh-crowded-30-\([0-9]*\)"/"fresh30-\1"/g' "$P/fresh-crowded-30/STARTS.json" > "$P/$R/STARTS.json"; $PY link_starts.py fresh-crowded-30; echo "Evaluation only: no corrections and no lessons from these attempts." > "$P/$R/EVALUATION-ONLY.txt"
export RECORDINGS="$P/rl-starts-1/data"  # The only folder the server reads; linked there. The first names were refused before the links were made (Dec 31 16:31Z).
rm -f rollouts_over; $PY -W ignore add_starts.py "$1" "$P/$R/STARTS.json" training > "add-$R.log" 2>&1; grep ready "add-$R.log" | tail -1 | cut -c1-300
SLOTS=${SLOTS:-32} WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh "$R" "$1" "$2" 20 2>&1 | grep -v -e objc -e jitc; say "FRESH $3 OVER"
