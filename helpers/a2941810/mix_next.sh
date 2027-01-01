#!/bin/bash
# After the tests, 28 December: the new scenes and the windows shortly before closing (GPU), then on from the state of turn-mix-2. usage: mix_next.sh SET UNTIL(HH:MM UTC)      SET: the scenes not used yet
cd "$(dirname "$0")"; . ./env.sh; SET=$1; gpu_busy && { say "GPU busy"; exit 1; }; [ -e THERMAL-STOP ] && exit 1; $PY cool.py heat-next.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
job() { $PY -W ignore turn_render.py "$@" 2>&1 | grep -v -e objc -e jitc | tail -2; }
[ -e "$SET.pkl" ] || job "$SET" "$SET.pkl" 6; [ -e near-old.pkl ] || job round-turn-turn-4 near-old.pkl 6 near=2000; [ -e near-new.pkl ] || job turns-new-1 near-new.pkl 6 near=900
kill $H; [ -e THERMAL-STOP ] && exit 1
SCRIPT=fast_mix2.py START="$LEGO_ROOT/outputs/turn-mix-2/state.pt" SEED=9 HOLD=${HOLD:-.5} SCENES=12 WITH_STAY=10 PAST=${PAST:-0} SMALLS=${SMALLS:-4} SMALL="round5-list.json" NEARS=6 NEAR="near-old.pkl near-new.pkl" bash mix_train.sh turn-mix-3 "$2" "turns-new.pkl $SET.pkl"
