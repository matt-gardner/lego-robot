#!/bin/bash
# A list of turned scenes as a set with its table; the barred piles are brought up to date. CPU, ~1.2 GB, ~2 minutes. usage: build_turns.sh SET LIST.json FOLDER      LIST below results/turn-data, FOLDER below the planner's folder, e.g. turns-round8 turned-scenes-round8.json corrections/grasp-turned-round8-20261229
set -euo pipefail; cd "$(dirname "$0")"; . ./env.sh; S=$1; D="$LEGO_ROOT/data/corrections"
[ -e "$D/$S/sft/CURRENT.json" ] || bash build_more_turns.sh "$S" "$2" -- "$3"
ls "$D/$S"/sft/indexes/*-v1.json > /dev/null 2>&1 || nice -n 19 "$PY" -W ignore extend_table.py "$S" round-dagger-1-2-3
nice -n 19 "$PY" -W ignore barred_piles.py $(ls "$D" | grep -i turn); cp "$LEGO_PLANNER/results/turn-data/${2%%:*}" "list-$S.json"; say "TURN SET READY $S"
