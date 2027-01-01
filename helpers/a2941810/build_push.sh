#!/bin/bash
# Push scenes with several goals (and commands) as a set of their own. CPU. usage: build_push.sh SET-NAME FOLDER [MORE-FOLDERS]      e.g. push-2 other-commands/push-goals-2 other-commands/push-goals-2-grasps (below the planner's folder, each with use.txt and CLOSED; the FIRST holds groups.json for all)      -> round-SET-NAME, push-groups-SET-NAME.json
set -euo pipefail; cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
S=$1; shift; P="$LEGO_PLANNER"; N=round-$S; FIRST=$1; F=(); U=()
[ -e "$P/$FIRST/groups.json" ] && [ -e "$P/$FIRST/CLOSED" ] || { say "no groups.json or not closed: $FIRST"; exit 1; }
for f in "$@"; do [ -e "$P/$f/CLOSED" ] && [ -s "$P/$f/use.txt" ] || { say "NOT CLOSED OR EMPTY, left out: $f"; continue; }; F+=("$f"); U+=("$P/$f/use.txt"); done
"$PY" -W ignore extend_set5.py "$N" round-4-B-without-faulty "${F[@]}" --only "${U[@]}" --replaces "${F[@]}" --name "$S"  # Many are in the base already; there they leave it first, or they would be left out as repeated.
"$PY" -W ignore merge_seen_winner.py "$N" ${SIGHT:-}  # SIGHT: the frames-....json of its new grasps (no blanks in the path), if it has any.
"$PY" -W ignore extend_table.py "$N" round-4-B-without-faulty
jq -cn --arg f "$P/$FIRST/groups.json" '[$f]' > "push-groups-$S.json"; say "PUSH SET READY $S"
