#!/bin/bash
# The split-half measure (halves.py) after the method test and real25.sh, one after the other, CPU, nice 19. Never two at once. touch halves-stop ends it before the next. usage: after_method.sh
cd "$(dirname "$0")"; . ./env.sh; export PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." DEVICE=cpu; H="$LEGO_ROOT/outputs/grpo-2/split-half"; rm -f halves-stop
until grep -q "^REAL grpo-2" real25.log; do [ -e halves-stop ] && exit 0; sleep 20; done
for U in 31 32; do until [ -e "$H/played-$U.pt" ] || grep -q "update $U was missed" keep-played.log; do [ -e halves-stop ] && exit 0; sleep 20; done
  [ -e halves-stop ] && exit 0; [ -e "$H/played-$U.pt" ] && nice -n 19 $PY -W ignore halves.py take "u$U" "$H/state-$((U - 1)).pt" "$H/played-$U.pt" && nice -n 19 $PY -W ignore halves.py show "u$U"; done
[ -e halves-stop ] && exit 0
nice -n 19 $PY -W ignore halves.py take pool-12-21 "$LEGO_ROOT/outputs/grpo-2/state-25.pt" "$LEGO_ROOT"/outputs/grpo-2-keep/played-*.pt && nice -n 19 $PY -W ignore halves.py show pool-12-21
echo "HALVES DONE"
