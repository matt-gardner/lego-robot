#!/bin/bash
# After the split-half of update 32: halves within a start for 32 (within.py), the true direction of a known signal at 31 (steer.py), then the tries of 12-21. CPU, nice 19, one at a time. touch halves-stop2 ends it before the next. usage: after_halves.sh
cd "$(dirname "$0")"; . ./env.sh; export PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." DEVICE=cpu; H="$LEGO_ROOT/outputs/grpo-2/split-half"; K="$LEGO_ROOT/outputs/grpo-2-keep"; rm -f halves-stop2
while pgrep -f "^bash after_method" > /dev/null; do [ -e halves-stop2 ] && exit 0; sleep 5; done
nice -n 19 $PY -W ignore within.py u32 "$H/played-32.pt"
nice -n 19 $PY -W ignore steer.py take u31 "$H/state-30.pt" "$H/played-31.pt" && nice -n 19 $PY -W ignore steer.py show u31 "$H/played-31.pt"
[ -e halves-stop2 ] && exit 0
nice -n 19 $PY -W ignore halves.py take pool-12-21 "$LEGO_ROOT/outputs/grpo-2/state-25.pt" "$K"/played-*.pt && nice -n 19 $PY -W ignore halves.py show pool-12-21 && nice -n 19 $PY -W ignore within.py pool-12-21 "$K"/played-*.pt
echo "ALL HALVES DONE"
