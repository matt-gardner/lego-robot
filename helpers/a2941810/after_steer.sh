#!/bin/bash
# Option B of the decision page checked on the kept tries of update 31 (all_decisions.py), then the tries of 12-21. CPU, nice 19, one at a time. touch halves-stop2 ends it before the next. usage: after_steer.sh
cd "$(dirname "$0")"; . ./env.sh; export PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." DEVICE=cpu; H="$LEGO_ROOT/outputs/grpo-2/split-half"; K="$LEGO_ROOT/outputs/grpo-2-keep"; rm -f halves-stop2
nice -n 19 $PY -W ignore all_decisions.py take u31 "$H/state-30.pt" "$H/played-31.pt" && nice -n 19 $PY -W ignore all_decisions.py show u31 "$H/played-31.pt"
[ -e halves-stop2 ] && exit 0
nice -n 19 $PY -W ignore halves.py take pool-12-21 "$LEGO_ROOT/outputs/grpo-2/state-25.pt" "$K"/played-*.pt && nice -n 19 $PY -W ignore halves.py show pool-12-21 && nice -n 19 $PY -W ignore within.py pool-12-21 "$K"/played-*.pt
echo "ALL HALVES DONE"
