#!/bin/bash
# Waits for 21f1f7ff's CLOSED set (at the latest until 20:55 UTC), then builds round-rl13.
cd "$(dirname "$0")"; . ./env.sh; END=$(date -j -u -f "%Y-%m-%d %H:%M:%S" "2026-12-29 20:55:00" +%s); R=results/rest-rl-1; O=other-commands/rest-rl-1/before-lift
closed() { [ -e "$LEGO_PLANNER/$R/CLOSED" ] || [ -e "$LEGO_PLANNER/$O/CLOSED" ]; }
until closed || [ "$(date +%s)" -ge "$END" ]; do sleep 5; done
REST=; closed && REST="$O=$R" || echo "WITHOUT the rest set, not closed" >> rl-forever.log
A=; for i in 1 2 3 4 5 6 7 8; do A="$A other-commands/rl-$i/before-lift=results/rl-$i"; done; for i in 1 2 3 4; do A="$A other-commands/rl-sft-1-batch-$i"; done; for i in 1 2 3; do A="$A other-commands/between-strokes-batch-$i"; done
nice bash build_rl.sh rl13 "7 8 9" "other-commands/strokes-7 other-commands/strokes-8 corrections/grasp-side-round9a=results/side-round9a $REST $A" > build-rl13.log 2>&1
grep -q "SET READY rl13" build-rl13.log && sed -i '' 's/round-rl12/round-rl13/' rl-options.sh
