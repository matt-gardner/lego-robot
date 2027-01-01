#!/bin/bash
# dagger-5's corrections as a set of their own on the winner's one, with roll lists and table. CPU, no pictures. usage: build5.sh LATEST(HH:MM UTC)
set -euo pipefail; cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P="$LEGO_PLANNER"; O=other-commands/dagger-5; N=round-dagger-5; END=$(date -j -u -f "%Y-%m-%d %H:%M" "$(date -u +%F) $1" +%s)
until [ -e "$P/results/dagger-5/CLOSED" ] && [ -e "$P/$O/places-after-pick/CLOSED" ] && [ -e "$P/$O/pushes-views/CLOSED" ]; do [ $(date +%s) -ge $END ] && { say "NOT WAITING ANY LONGER"; break; }; sleep 2; done
F=(); U=()
add() { if [ -e "$P/$2" ] && [ -e "$(dirname "$P/$2")/CLOSED" ]; then F+=("$O/$1"); U+=("$P/$2"); say "$1: $(grep -c . "$P/$2")"; else say "MISSING: $1"; fi; }
add before-lift results/dagger-5/use.txt; add places-after-pick $O/places-after-pick/use.txt; add pushes-views $O/pushes-views/use.txt
[ ${#F[@]} -gt 0 ] || { say "no corrections at all"; exit 1; }
"$PY" -W ignore extend_set5.py "$N" round-4-B-without-faulty "${F[@]}" --only "${U[@]}" --name dagger-5
"$PY" -W ignore merge_seen_winner.py "$N" "$P/results/dagger-5/frames.json"
"$PY" -W ignore extend_table.py "$N" round-4-B-without-faulty
say "SET READY"
