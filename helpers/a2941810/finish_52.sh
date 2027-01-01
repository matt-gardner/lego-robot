#!/bin/bash
# Goes on with build_next.sh 52 after its merge step stopped at four grasps without frames (frames_missing.py gave them). The set itself was checked and stands: refused {}, no leak.
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER"; N=52; export OMP_NUM_THREADS=1
F=(); for r in $(grep "sets:" build-next-52.log | tr ' ' '\n' | sed -n 's/.*=\(results\/.*\)/\1/p') results/dagger-7 results/dagger-8 results/dagger-9 results/dagger-7-early results/dagger-8-early results/dagger-9-early results/side-round9a results/side-round9b results/side-round9c results/heap-hands-703; do [ -e "$P/$r/frames.json" ] && F+=("$P/$r/frames.json"); done
"$PY" -W ignore merge_seen_winner.py round-rl$N "${F[@]}" "frames-missing-$N.json" >> build-rl$N.log 2>&1 || { say "MERGE FAILED"; tail -2 build-rl$N.log | cut -c1-300; exit 1; }
nice -n 5 "$PY" -W ignore extend_table.py round-rl$N round-4-B-without-faulty >> build-rl$N.log 2>&1 || { say "TABLE FAILED"; tail -2 build-rl$N.log; exit 1; }
say "SET READY rl$N" | tee -a build-rl$N.log
sed -n '11,$p' build_next.sh | grep -v '^grep "checked:"' > build-rest-$N.sh; [ "$(wc -l < build-rest-$N.sh)" -ge 1 ] || { say "no rest"; exit 1; }
. "./build-rest-$N.sh"
