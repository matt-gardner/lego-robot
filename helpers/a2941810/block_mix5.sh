#!/bin/bash
# Block of 29 December, 02:50Z on, after the play of dagger-6: rendering, then the training of turn-mix-5 from turn-mix-4's state. usage: block_mix5.sh RENDER-UNTIL TRAIN-UNTIL (both HH:MM UTC, same day)
cd "$(dirname "$0")"; . ./env.sh; STOP=$(date -j -u -f "%Y-%m-%d %H:%M:%S" "$(date -u +%F) $1:00" +%s); R=dagger-6
until [ -e "$LEGO_PLANNER/other-commands/$R/attempts/CLOSED" ]; do pgrep -f "play_round.sh $R" > /dev/null || { sleep 8; break; }; sleep 1; done; for i in $(seq 1 60); do gpu_busy > /dev/null || break; sleep 1; done
gpu_busy && { say "GPU busy"; exit 1; }; [ -e THERMAL-STOP ] && exit 1; rm -f mix_share.json; $PY cool.py heat-next.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
clean() { grep -v -e objc -e jitc -e "^$"; }
job() { [ -e "$2" ] && return; [ $(date +%s) -ge $STOP ] && { say "no time for $2"; return; }; say "renders $2"; $PY -W ignore turn_render.py "$@" 2>&1 | clean | tail -2; }
MORE_T=; LISTS="round5-list.json round6-list.json"; REPLACES=
for S in turns-replace turns-round8; do grep -q "TURN SET READY $S" build-$S.log 2>/dev/null || { say "$S is not built, left out"; continue; }; job $S $S.pkl 6; job $S shut-$S.pkl 6 shut=900; job $S early-$S.pkl 6 early=900; [ -e $S.pkl ] && { MORE_T="$MORE_T $S.pkl"; LISTS="$LISTS list-$S.json"; [ $S = turns-replace ] && REPLACES=list-$S.json; }; done; export REPLACES
job turns-round6 shut-round6.pkl 6 shut=900; job turns-round5 shut-round5.pkl 6 shut=1500
for S in push-new push-old; do grep -q "PUSH SET READY $S" build-$S.log 2>/dev/null && [ ! -e $S.pt ] && { say "renders the scenes $S"; $PY -W ignore fresh_render.py round-$S $S $S.pt 6 decision 2>&1 | clean | tail -3; }; done
job turns-new-1 shut-new.pkl 6 shut=1200; job round-turn-turn-4 shut-old.pkl 6 shut=1800
until grep -q "SET READY\|no corrections at all\|Error" build-$R.log 2>/dev/null; do [ $(date +%s) -ge $((STOP - 60)) ] && break; sleep 2; done
grep -q "SET READY" build-$R.log && { say "renders the corrections"; $PY -W ignore fresh_render.py round-$R $R fresh-6.pt 6 2>&1 | clean | tail -3; }
[ -e fresh-5b.pt ] || { say "renders the corrections of dagger-5 again, with their moments"; $PY -W ignore fresh_render.py round-dagger-5 dagger-5 fresh-5b.pt 6 2>&1 | clean | tail -2; }
kill $H; [ -e THERMAL-STOP ] && exit 1; ALL=(); for f in shut-turns-replace early-turns-replace shut-turns-round8 early-turns-round8 shut-round6 shut-round5 shut-new shut-old near-old near-new near-round5 near-round6 mid-round5 early-round6 early-round5 early-new early-old; do [ -e $f.pkl ] && ALL+=($f.pkl); done
$PY -W ignore same_all.py $(ls shut-*.pkl) 2>&1 | clean | tail -5; OWN=(); for f in fresh-5b.pt fresh-6.pt; do [ -e $f ] && { if $PY -W ignore check_parts.py $f near-dry.pkl 2>&1 | clean | tail -2 && [ "${PIPESTATUS[0]}" = 0 ]; then OWN+=($f); else say "$f DOES NOT FIT, left out"; fi; }; done
PUSH=; for S in push-new push-old; do [ -e $S.pt ] && { if $PY -W ignore check_parts.py $S.pt near-dry.pkl 2>&1 | clean | tail -2 && [ "${PIPESTATUS[0]}" = 0 ]; then PUSH="$PUSH $S.pt"; else say "$S DOES NOT FIT, left out"; fi; }; done; export PUSH PUSH_GROUPS="$(cat push-groups-push-*.json 2>/dev/null | jq -cs 'add // []')"
export FRESH="${OWN[*]}" SCRIPT=fast_mix2.py START="$LEGO_ROOT/outputs/turn-mix-4/state.pt" SEED=13 HOLD=.5 SCENES=8 WITH_STAY=7 SMALLS=3 SMALL="$LISTS" CLOSINGS=8 FASTS=6 NEARS=2 EARLYS=4 PUSHES=2 FRESHES=10 FRESH_WEIGHT=.3 NEAR="${ALL[*]}"
T="turns-new.pkl turns-round5.pkl turns-round6.pkl$MORE_T"; bash mix_train.sh turn-mix-5 "$2" "$T"
if [ ! -e "$LEGO_ROOT/outputs/turn-mix-5/state.pt" ] && [ ! -e mix_stop ] && [ ! -e THERMAL-STOP ] && [ -n "$PUSH$FRESH" ]; then say "FAILED EARLY: once more without push scenes and fresh corrections, as turn-mix-5b"; unset PUSH FRESH; bash mix_train.sh turn-mix-5b "$2" "$T"; fi
