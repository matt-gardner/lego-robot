#!/bin/bash
# After the first 106: is the live path the stored one, picture or past, then turn-mix-2's own play on training piles. usage: checks_then_play.sh MINUTES
cd "$(dirname "$0")"; . ./env.sh; until grep -q "=== the 106, new seeds\|no time for new seeds" tests-mix2.log; do sleep 1; done
for p in $(pgrep -f "mix_tests.sh turnmix2") $(pgrep -f "tests_then_noise.sh"); do kill $p 2>/dev/null; done; sleep 1; for p in $(pgrep -f "validate.py play.*turnmix2-seeds2"); do kill $p; done; sleep 6; for p in $(pgrep -f "cool.py heat-play"); do kill $p; done
gpu_busy && { say "GPU busy"; exit 1; }; $PY cool.py heat-checks.jsonl & H=$!
$PY -W ignore live_check.py test29-turnmix2 turn-mix-2/training/averaged 2>&1 | grep -v objc | tail -5; $PY -W ignore swap_test.py mix2=turn-mix-2/training/averaged 2>&1 | grep -v -e objc -e "^{" | tail -5; kill $H; say "CHECKS DONE"
for p in $(pgrep -f "add_starts.py sft-heaps-11 "); do kill $p; done; sleep 1
bash play_round.sh dagger-4 sft-heaps-11 turn-mix-2/training/averaged "$1"
