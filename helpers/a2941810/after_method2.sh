#!/bin/bash
# After real25.sh: the mirror control of the method test (mirror.py, log mirror.log), then the split-half measure. CPU, nice 19, never two at once. usage: after_method2.sh
cd "$(dirname "$0")"; . ./env.sh; export PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." DEVICE=cpu; rm -f halves-stop
until grep -q "^REAL grpo-2" real25.log; do [ -e halves-stop ] && exit 0; sleep 10; done
( for M in nft grpo; do [ -e halves-stop ] && exit 0; nice -n 19 $PY -W ignore mirror.py make $M && nice -n 19 $PY -W ignore nft_big.py ask $M-mirror; done; $PY mirror.py show nft grpo ) > mirror.log 2>&1
exec bash after_method.sh
