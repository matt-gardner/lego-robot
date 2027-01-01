#!/bin/bash
# The corrections of a round of own attempts as a set of their own on the winner's one. CPU. usage: build_own.sh dagger-6 LATEST(seconds since 1970)
set -euo pipefail; cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=$1; END=$2; P="$LEGO_PLANNER"; O=other-commands/$R; N=round-$R
until [ -e "$P/results/$R/CLOSED" ] && [ -e "$P/$O/places-after-pick/CLOSED" ] && [ -e "$P/$O/pushes-views/CLOSED" ]; do [ $(date +%s) -ge $END ] && { say "NOT WAITING ANY LONGER"; break; }; sleep 2; done
F=(); U=()
add() { if [ -e "$P/$2" ] && [ -e "$(dirname "$P/$2")/CLOSED" ]; then F+=("$O/$1"); U+=("$P/$2"); say "$1: $(grep -c . "$P/$2")"; else say "MISSING: $1"; fi; }
add before-lift results/$R/use.txt; add places-after-pick $O/places-after-pick/use.txt; add pushes-views $O/pushes-views/use.txt
for more in ${MORE:-}; do [ -e "$P/$more/CLOSED" ] && { F+=("$more"); U+=("$P/$more/use.txt"); say "$more: $(grep -c . "$P/$more/use.txt")"; } || say "MISSING: $more"; done  # Later corrections of an earlier round, with their folder below the planner's.
[ ${#F[@]} -gt 0 ] || { say "no corrections at all"; exit 1; }
"$PY" -W ignore extend_set5.py "$N" round-4-B-without-faulty "${F[@]}" --only "${U[@]}" --name "$R"
"$PY" -W ignore merge_seen_winner.py "$N" "$P/results/$R/frames.json"
"$PY" -W ignore extend_table.py "$N" round-4-B-without-faulty
say "SET READY"
