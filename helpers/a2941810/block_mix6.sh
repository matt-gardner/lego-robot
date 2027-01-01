#!/bin/bash
# Block of 29 December, 08:50Z on, after the play of dagger-7: rendering, then the training of turn-mix-6 from turn-mix-5's state. usage: NEW_T="set ..." STAYS="set ..." NEW_P="set ..." block_mix6.sh RENDER-UNTIL TRAIN-UNTIL (both HH:MM UTC, same day)
# NEW_T: new turned scenes (build_turns.sh); STAYS: sets of single stays; NEW_P: new push scenes (build_push.sh). A set that is not built by then is left out.
cd "$(dirname "$0")"; . ./env.sh; STOP=$(date -j -u -f "%Y-%m-%d %H:%M:%S" "$(date -u +%F) $1:00" +%s); R=dagger-7
until [ -e "$LEGO_PLANNER/other-commands/$R/attempts/CLOSED" ]; do pgrep -f "play_round.sh $R" > /dev/null || { sleep 8; break; }; sleep 1; done; for i in $(seq 1 60); do gpu_busy > /dev/null || break; sleep 1; done
gpu_busy && { say "GPU busy"; exit 1; }; [ -e THERMAL-STOP ] && exit 1; rm -f mix_share.json; $PY cool.py heat-next.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
clean() { grep -v -e objc -e jitc -e "^$"; }
job() { [ -e "$2" ] && return; [ $(date +%s) -ge $STOP ] && { say "no time for $2"; return; }; say "renders $2"; $PY -W ignore turn_render.py "$@" 2>&1 | clean | tail -2; }
built() { grep -q "$1 SET READY $2" "build-$2.log" 2>/dev/null || { say "$2 is not built, left out"; return 1; }; }
MORE_T=; REPLACES=list-turns-replace.json; LISTS="round5-list.json round6-list.json list-turns-replace.json list-turns-round8.json"; NEARS_NEW=()
for S in $NEW_T; do built TURN $S || continue; job $S $S.pkl 6; job $S turning-$S.pkl 6 turning=900; job $S early-$S.pkl 6 early=600; [ -e $S.pkl ] && { MORE_T="$MORE_T $S.pkl"; LISTS="$LISTS list-$S.json"; case $S in turns-replace*) REPLACES="$REPLACES list-$S.json";; esac; }; NEARS_NEW+=(turning-$S early-$S); done
for S in $STAYS; do built TURN $S || continue; job $S $S.pkl 6; NEARS_NEW+=($S); done
for S in $NEW_P; do built PUSH $S && [ ! -e $S.pt ] && { say "renders the scenes $S"; $PY -W ignore fresh_render.py round-$S $S $S.pt 6 decision 2>&1 | clean | tail -3; }; done
[ -e push-commands.pt ] || { say "renders the scenes with several commands"; $PY -W ignore fresh_render.py round-dagger-6 commands push-commands.pt 6 decision only=command-pairs/only.json 2>&1 | clean | tail -3; }
until grep -q "SET READY\|no corrections at all\|Error" build-$R.log 2>/dev/null; do [ $(date +%s) -ge $((STOP - 60)) ] && break; sleep 2; done
grep -q "SET READY" build-$R.log && { say "renders the corrections"; $PY -W ignore fresh_render.py round-$R $R fresh-7.pt 6 2>&1 | clean | tail -3; }
job turns-round8 turning-round8.pkl 6 turning=200; job turns-round5 turning-round5.pkl 6 turning=900; job turns-round6 turning-round6.pkl 6 turning=560; job turns-new-1 turning-new.pkl 6 turning=900; job round-turn-turn-4 turning-old.pkl 6 turning=1200
kill $H; [ -e THERMAL-STOP ] && exit 1; ALL=(); for f in "${NEARS_NEW[@]}" turning-round8 turning-round5 turning-round6 turning-new turning-old shut-turns-replace early-turns-replace shut-turns-round8 early-turns-round8 shut-round6 shut-round5 shut-new shut-old near-old near-new near-round5 near-round6 mid-round5 early-round6 early-round5 early-new early-old; do [ -e $f.pkl ] && ALL+=($f.pkl); done
$PY -W ignore same_all.py $(ls turning-*.pkl) 2>&1 | clean | tail -9; OWN=(); for f in fresh-5b.pt fresh-6.pt fresh-7.pt; do [ -e $f ] && { if $PY -W ignore check_parts.py $f near-dry.pkl 2>&1 | clean | tail -2 && [ "${PIPESTATUS[0]}" = 0 ]; then OWN+=($f); else say "$f DOES NOT FIT, left out"; fi; }; done
PUSH=; for S in $NEW_P push-commands push-new push-old; do [ -e $S.pt ] && { if $PY -W ignore check_parts.py $S.pt near-dry.pkl 2>&1 | clean | tail -2 && [ "${PIPESTATUS[0]}" = 0 ]; then PUSH="$PUSH $S.pt"; else say "$S DOES NOT FIT, left out"; fi; }; done; export PUSH PUSH_GROUPS="$(cat push-groups-push-*.json 2>/dev/null | jq -cs 'add // []')"
export REPLACES FRESH="${OWN[*]}" SCRIPT=fast_mix2.py START="$LEGO_ROOT/outputs/turn-mix-5/state.pt" LEAVE_OUT=leave-out-stored.json SEED=17 HOLD=.5 SCENES=8 WITH_STAY=7 SMALLS=4 SMALL="$LISTS" CLOSINGS=5 FASTS=4 NEARS=2 EARLYS=4 MIDDLES=6 PUSHES=2 MIXED=1 FRESHES=10 FRESH_WEIGHT=.3 NEAR="${ALL[*]}"
T="turns-new.pkl turns-round5.pkl turns-round6.pkl turns-replace.pkl turns-round8.pkl$MORE_T"; bash mix_train.sh turn-mix-6 "$2" "$T"
failed() { [ ! -e "$LEGO_ROOT/outputs/$1/state.pt" ] && [ ! -e mix_stop ] && [ ! -e THERMAL-STOP ]; }
if failed turn-mix-6; then say "FAILED EARLY: once more with the new parts off (as turn-mix-5 was drawn) and all data, as turn-mix-6b"; export MIDDLES=0 CLOSINGS=8 FASTS=6; unset LEAVE_OUT; PUSH="${PUSH/ push-commands.pt/}"; bash mix_train.sh turn-mix-6b "$2" "$T"
  if failed turn-mix-6b; then say "FAILED AGAIN: without push scenes and fresh corrections, as turn-mix-6c"; unset PUSH FRESH; bash mix_train.sh turn-mix-6c "$2" "$T"; fi; fi
