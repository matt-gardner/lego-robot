#!/bin/bash
# Block 28 Dec, 22:50-00:50Z, after the play: rendering (corrections first), then the training from turn-mix-3. usage: block_mix4.sh RENDER-UNTIL(HH:MM UTC) TRAIN-UNTIL(HH:MM UTC, may be after midnight: then give 24:35)
cd "$(dirname "$0")"; . ./env.sh; DAY=$(date -u +%F); MID=$(date -j -u -f "%Y-%m-%d %H:%M:%S" "$DAY 00:00:00" +%s); at() { echo $((MID + 10#${1%:*} * 3600 + 10#${1#*:} * 60)); }; STOP=$(at "$1")
until [ -e "$LEGO_PLANNER/other-commands/dagger-5/attempts/CLOSED" ]; do pgrep -f "play_round.sh dagger-5" > /dev/null || { sleep 8; break; }; sleep 1; done; for i in $(seq 1 60); do gpu_busy > /dev/null || break; sleep 1; done
gpu_busy && { say "GPU busy"; exit 1; }; [ -e THERMAL-STOP ] && exit 1; $PY cool.py heat-next.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
job() { [ -e "$2" ] && return; [ $(date +%s) -ge $STOP ] && { say "no time for $2"; return; }; say "renders $2"; $PY -W ignore turn_render.py "$@" 2>&1 | grep -v -e objc -e jitc | tail -2; }
if grep -q "ROUND 6 READY" build6.log 2>/dev/null; then job turns-round6 turns-round6.pkl 6; job turns-round6 early-round6.pkl 6 early=1200; else say "round 6 is not built, left out"; fi
job turns-round5 early-round5.pkl 6 early=1200; job turns-new-1 early-new.pkl 6 early=1200; job round-turn-turn-4 early-old.pkl 6 early=2500
until grep -q "SET READY\|no corrections at all\|Error" build5.log 2>/dev/null; do [ $(date +%s) -ge $((STOP - 60)) ] && break; sleep 2; done
grep -q "SET READY" build5.log && { say "renders the corrections"; $PY -W ignore fresh_render.py round-dagger-5 dagger-5 fresh-5.pt 6 2>&1 | grep -v -e objc -e jitc | tail -3; }
job turns-round5 mid-round5.pkl 6 mid=700; job turns-round5 near-round5.pkl 6 near=700
kill $H; [ -e THERMAL-STOP ] && exit 1; ALL=(); for f in near-old near-new near-round5 mid-round5 early-round6 early-round5 early-new early-old; do [ -e $f.pkl ] && ALL+=($f.pkl); done; [ -e fresh-5.pt ] && { if $PY -W ignore check_parts.py fresh-5.pt near-dry.pkl 2>&1 | grep -v -e objc -e jitc | tail -2 && [ "${PIPESTATUS[0]}" = 0 ]; then export FRESH=fresh-5.pt; else say "THE FRESH CORRECTIONS DO NOT FIT, left out"; fi; }
R6=; [ -e turns-round6.pkl ] && R6=turns-round6.pkl; UNTIL_=$2; [ "${2%:*}" = 24 ] && UNTIL_="24:${2#*:}"
export SCRIPT=fast_mix2.py START="$LEGO_ROOT/outputs/turn-mix-3/state.pt" SEED=11 HOLD=.5 SCENES=10 WITH_STAY=8 SMALLS=4 SMALL="round5-list.json round6-list.json" NEARS=6 EARLYS=8 FRESHES=8 NEAR="${ALL[*]}"
bash mix_train.sh turn-mix-4 "$UNTIL_" "turns-new.pkl turns-round5.pkl $R6"
if [ ! -e "$LEGO_ROOT/outputs/turn-mix-4/state.pt" ] && [ ! -e mix_stop ] && [ ! -e THERMAL-STOP ] && [ -n "$FRESH" ]; then say "FAILED EARLY: once more without the fresh corrections, as turn-mix-4b"; unset FRESH; bash mix_train.sh turn-mix-4b "$UNTIL_" "turns-new.pkl turns-round5.pkl $R6"; fi
