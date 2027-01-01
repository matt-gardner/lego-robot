#!/bin/bash
# Round 8: after the play of dagger-8 the rendering, then turn-mix-7 from turn-mix-6's state. usage: NEW_T="set ..." NEW_P="set ..." block_mix7.sh RENDER-UNTIL TRAIN-UNTIL (both HH:MM UTC, same day)
# What needs no corrections is rendered first; a set that is not built by then is left out.
cd "$(dirname "$0")"; . ./env.sh; R=dagger-8; N=turn-mix-7; at() { date -j -u -f "%Y-%m-%d %H:%M:%S" "$(date -u +%F) $1:00" +%s; }; STOP=$(at $1)
until [ -e "$LEGO_PLANNER/other-commands/$R/attempts/CLOSED" ]; do pgrep -f "play_round.sh $R" > /dev/null || { sleep 8; break; }; sleep 1; done; for i in $(seq 1 60); do gpu_busy > /dev/null || break; sleep 1; done
gpu_busy && { say "GPU busy"; exit 1; }; [ -e THERMAL-STOP ] && exit 1; rm -f mix_share.json; $PY cool.py heat-next.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
clean() { grep -v -e objc -e jitc -e "^$"; }; time_left() { [ $(date +%s) -lt $STOP ] || { say "no time for $1"; return 1; }; }
job() { [ -e "$2" ] || { time_left "$2" && { say "renders $2"; $PY -W ignore turn_render.py "$@" 2>&1 | clean | tail -2; }; }; }
fresh() { [ -e "$3" ] || { time_left "$3" && { say "renders $3"; $PY -W ignore fresh_render.py "$1" "$2" "$3" 6 $4 2>&1 | clean | tail -2; }; }; }
built() { grep -q "SET READY $2" "build-$2.log" 2>/dev/null || { say "$2 is not built, left out"; return 1; }; }
corrections() { grep -q "SET READY" build-$R.log 2>/dev/null && fresh round-$R $R fresh-8.pt; }
grep -q "SET READY sink" build-sink.log && fresh round-sink sink fresh-sink.pt
grep -q "SET READY early7" build-early7.log && fresh round-early7 early7 fresh-early7.pt
for S in $NEW_P; do built PUSH $S && fresh round-$S $S $S.pt decision; done; corrections
MORE_T=; MORE_L=; REPLACES="list-turns-replace.json list-turns-replace-2.json"; NEARS_NEW=()
for S in $NEW_T; do built TURN $S || continue; job $S $S.pkl 6; job $S turning-$S.pkl 6 turning=900; job $S early-$S.pkl 6 early=600; [ -e $S.pkl ] && { MORE_T="$MORE_T $S.pkl"; MORE_L="$MORE_L list-$S.json"; case $S in turns-replace*) REPLACES="$REPLACES list-$S.json";; esac; }; NEARS_NEW+=(turning-$S early-$S); corrections; done
[ -e turning-ordinary.pkl ] || { time_left turning-ordinary.pkl && { say "renders turning-ordinary.pkl"; $PY -W ignore ordinary_turning.py turning-ordinary.pkl 6 2>&1 | clean | tail -3; }; }
until [ -e fresh-8.pt ] || grep -q "no corrections at all\|Error" build-$R.log 2>/dev/null; do [ $(date +%s) -ge $STOP ] && break; corrections; sleep 2; done
kill $H; [ -e THERMAL-STOP ] && exit 1
ALL=(); for f in "${NEARS_NEW[@]}" turning-ordinary turning-turns-round9 early-turns-round9 turning-turns-replace-2 early-turns-replace-2 turning-round8 turning-round5 turning-round6 turning-new turning-old shut-turns-replace early-turns-replace shut-turns-round8 early-turns-round8 shut-round6 shut-round5 shut-new shut-old near-old near-new near-round5 near-round6 mid-round5 early-round6 early-round5 early-new early-old; do [ -e $f.pkl ] && ALL+=($f.pkl) || say "MISSING $f"; done
NEW_ROWS=(); for f in "${NEARS_NEW[@]}" turning-ordinary; do [ -e $f.pkl ] && NEW_ROWS+=($f.pkl); done
$PY -W ignore same_all.py "${NEW_ROWS[@]}" > same7.log 2>&1 || { say "ANSWERS DIFFER, the ordinary windows are left out"; ALL=(${ALL[@]/turning-ordinary.pkl/}); }; clean < same7.log | cut -c1-200 | tail -6
fits() { if $PY -W ignore check_parts.py $1 near-dry.pkl 2>&1 | clean | tail -1 | cut -c1-150 && [ "${PIPESTATUS[0]}" = 0 ]; then return 0; else say "$1 DOES NOT FIT, left out"; return 1; fi; }
OWN=(fresh-5b.pt fresh-6.pt fresh-7.pt); for f in fresh-sink.pt fresh-early7.pt fresh-8.pt; do [ -e $f ] && fits $f && OWN+=($f); done
PUSH="push-2.pt push-commands.pt push-new.pt push-old.pt"; for S in $NEW_P; do [ -e $S.pt ] && fits $S.pt && PUSH="$PUSH $S.pt"; done; export PUSH PUSH_GROUPS="$(cat push-groups-push-*.json | jq -cs 'add // []')"
export REPLACES FRESH="${OWN[*]}" SCRIPT=fast_mix2.py START="$LEGO_ROOT/outputs/turn-mix-6/state.pt" LEAVE_OUT=leave-out-stored.json SEED=19 HOLD=.5 SCENES=8 WITH_STAY=7 SMALLS=4 SMALL="round5-list.json round6-list.json list-turns-replace.json list-turns-round8.json list-turns-round9.json list-turns-replace-2.json$MORE_L" CLOSINGS=5 FASTS=4 NEARS=2 EARLYS=4 MIDDLES=6 PUSHES=3 MIXED=0 FRESHES=10 FRESH_WEIGHT=.3 NEAR="${ALL[*]}"
for i in $(seq 1 60); do pgrep -f "dump_light|turn_render|ordinary_turning|fresh_render|fast_mix" > /dev/null || break; [ $i = 1 ] && say "something of mine is still ending"; sleep 1; done
T="turns-new.pkl turns-round5.pkl turns-round6.pkl turns-replace.pkl turns-round8.pkl turns-round9.pkl turns-replace-2.pkl$MORE_T"; bash mix_train.sh $N "$2" "$T"
if [ ! -e "$LEGO_ROOT/outputs/$N/state.pt" ] && [ ! -e mix_stop ] && [ ! -e THERMAL-STOP ]; then say "FAILED EARLY: once more with last round's files alone and the corrections, as ${N}b"; NEAR="${NEAR/turning-ordinary.pkl /}"; for S in $NEW_P; do PUSH="${PUSH/ $S.pt/}"; done; export NEAR PUSH; bash mix_train.sh ${N}b "$2" "$T"; fi
