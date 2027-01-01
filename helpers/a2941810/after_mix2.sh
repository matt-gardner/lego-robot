#!/bin/bash
cd "$(dirname "$0")"; . ./env.sh; until grep -q "TRAINING OVER" mix-train-2.log; do [ "$(date -u +%H%M)" -ge 1647 ] && exit; sleep 1; done; sleep 3
$PY cool.py heat-after.jsonl & H=$!; DUMP="$W/plans-157-mix2.npz" timeout 130 $PY -W ignore closing_check.py play winner=clean-corrections/training/averaged mix2=turn-mix-2/training/averaged 2>/dev/null | grep -v "^{" ; kill $H; $PY roll_fit.py plans-157-mix2.npz; say "AFTER DONE"
