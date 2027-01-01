#!/bin/bash
# Round 6 of the turned scenes as a set, with its table and the list of barred piles brought up to date. CPU.
set -euo pipefail; cd "$(dirname "$0")"; . ./env.sh; S=turns-round6; D="$LEGO_ROOT/data/corrections"
[ -e "$D/$S/sft/CURRENT.json" ] || bash build_more_turns.sh $S turned-scenes-round6.json -- corrections/grasp-turned-round6-20261228
ls "$D/$S"/sft/indexes/*-v1.json > /dev/null 2>&1 || nice -n 19 "$PY" -W ignore extend_table.py $S round-dagger-1-2-3
nice -n 19 "$PY" -W ignore barred_piles.py $(ls "$D" | grep -i turn); say "ROUND 6 READY"
