#!/bin/bash
# Round 9: after the play of dagger-9 the rendering, then turn-mix-8 from turn-mix-7's state. usage: NEW_T="set ..." NEW_P="set ..." EXTRA="set ..." block_mix8.sh RENDER-UNTIL TRAIN-UNTIL (both HH:MM UTC, same day)
# NEW_T: turned scenes not rendered yet; NEW_P: push scenes; EXTRA: corrections as sets of their own (build_extra.sh). A set that is not built by then is left out.
cd "$(dirname "$0")"; . ./env.sh; R=dagger-9; N=turn-mix-8; FROM=turn-mix-7; [ -e "$LEGO_ROOT/outputs/$FROM/state.pt" ] || FROM=turn-mix-7b; at() { date -j -u -f "%Y-%m-%d %H:%M:%S" "$(date -u +%F) $1:00" +%s; }; STOP=$(at $1)
until [ -e "$LEGO_PLANNER/other-commands/$R/attempts/CLOSED" ]; do pgrep -f "play_round.sh $R" > /dev/null || { sleep 8; break; }; sleep 1; done; for i in $(seq 1 60); do gpu_busy > /dev/null || break; sleep 1; done
gpu_busy && { say "GPU busy"; exit 1; }; [ -e THERMAL-STOP ] && exit 1; rm -f mix_share.json; $PY cool.py heat-next.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
clean() { grep -v -e objc -e jitc -e "^$"; }; time_left() { [ $(date +%s) -lt $STOP ] || { say "no time for $1"; return 1; }; }
job() { [ -e "$2" ] || { time_left "$2" && { say "renders $2"; $PY -W ignore turn_render.py "$@" 2>&1 | clean | tail -2; }; }; }
fresh() { [ -e "$3" ] || { time_left "$3" && { say "renders $3"; $PY -W ignore fresh_render.py "$1" "$2" "$3" 6 $4 2>&1 | clean | tail -2; }; }; }
built() { grep -q "SET READY $2" "build-$2.log" 2>/dev/null || { say "$2 is not built, left out"; return 1; }; }
SIDE_FILES=(); sides() { for S in $NEW_S; do [ -e fresh-$S.pt ] || { built SET $S && fresh round-$S $S fresh-$S.pt; }; done; }  # NEW_S: hands beside the piece, sets of build_extra.sh, with a draw of their own.
corrections() { grep -q "SET READY" build-$R.log 2>/dev/null && fresh round-$R $R fresh-9.pt; }
OWN=(fresh-5b.pt fresh-6.pt fresh-7.pt fresh-sink.pt fresh-early7.pt fresh-8.pt); NEW_OWN=(); corrections; sides
for S in $EXTRA; do built SET $S && fresh round-$S $S fresh-$S.pt; NEW_OWN+=(fresh-$S.pt); done
for S in $NEW_P; do built PUSH $S && fresh round-$S $S $S.pt decision; done; corrections
OLD_T="turns-round10 turns-round10b turns-replace-3"; MORE_T=; MORE_L=; REPLACES="list-turns-replace.json list-turns-replace-2.json"; NEARS_NEW=()
for S in $NEW_T $OLD_T; do built TURN $S || continue; job $S $S.pkl 6; job $S turning-$S.pkl 6 turning=900; job $S early-$S.pkl 6 early=600; [ -e $S.pkl ] && { MORE_T="$MORE_T $S.pkl"; MORE_L="$MORE_L list-$S.json"; case $S in turns-replace*) REPLACES="$REPLACES list-$S.json";; esac; }; NEARS_NEW+=(turning-$S early-$S); corrections; done
until [ -e fresh-9.pt ] || grep -q "no corrections at all\|Error" build-$R.log 2>/dev/null; do [ $(date +%s) -ge $STOP ] && break; corrections; sleep 2; done
sides  # Once more: what was built only in the meantime.
kill $H; [ -e THERMAL-STOP ] && exit 1
ALL=(); for f in "${NEARS_NEW[@]}" turning-ordinary turning-turns-round9 early-turns-round9 turning-turns-replace-2 early-turns-replace-2 turning-round8 turning-round5 turning-round6 turning-new turning-old shut-turns-replace early-turns-replace shut-turns-round8 early-turns-round8 shut-round6 shut-round5 shut-new shut-old near-old near-new near-round5 near-round6 mid-round5 early-round6 early-round5 early-new early-old; do [ -e $f.pkl ] && ALL+=($f.pkl) || say "MISSING $f"; done
fits() { if $PY -W ignore check_parts.py $1 near-dry.pkl 2>&1 | clean | tail -1 | cut -c1-150 && [ "${PIPESTATUS[0]}" = 0 ]; then return 0; else say "$1 DOES NOT FIT, left out"; return 1; fi; }
for f in "${NEW_OWN[@]}" fresh-9.pt; do [ -e $f ] && fits $f && OWN+=($f); done
for S in $NEW_S; do [ -e fresh-$S.pt ] && fits fresh-$S.pt && SIDE_FILES+=(fresh-$S.pt); done; export SIDE="${SIDE_FILES[*]}" SIDES=4 MASKS=${MASKS:-12} HEAD_ALONE=200; say "sideways: ${SIDE:-none}"
PUSH="push-2.pt push-commands.pt push-new.pt push-old.pt push-3.pt push-4.pt"; for S in $NEW_P; do [ -e $S.pt ] && fits $S.pt && PUSH="$PUSH $S.pt"; done; export PUSH PUSH_GROUPS="$(cat push-groups-push-*.json | jq -cs 'add // []')"
export REPLACES FRESH="${OWN[*]}" SCRIPT=fast_mix2.py START="$LEGO_ROOT/outputs/$FROM/state.pt" LEAVE_OUT=leave-out-stored.json SEED=23 HOLD=.5 SCENES=8 WITH_STAY=7 SMALLS=4 SMALL="round5-list.json round6-list.json list-turns-replace.json list-turns-round8.json list-turns-round9.json list-turns-replace-2.json$MORE_L" CLOSINGS=5 FASTS=4 NEARS=2 EARLYS=4 MIDDLES=6 PUSHES=3 MIXED=0 FRESHES=6 FRESH_WEIGHT=.3 NEAR="${ALL[*]}"
for i in $(seq 1 60); do pgrep -f "dump_light|turn_render|ordinary_turning|fresh_render|fast_mix" > /dev/null || break; [ $i = 1 ] && say "something of mine is still ending"; sleep 1; done
T="turns-new.pkl turns-round5.pkl turns-round6.pkl turns-replace.pkl turns-round8.pkl turns-round9.pkl turns-replace-2.pkl$MORE_T"; bash mix_train.sh $N "$2" "$T"
if [ ! -e "$LEGO_ROOT/outputs/$N/state.pt" ] && [ ! -e mix_stop ] && [ ! -e THERMAL-STOP ]; then say "FAILED EARLY: once more with last round's files alone, as ${N}b"; export SIDE= MASKS=0 SCRIPT=fast_mix2-round8.py FRESH="fresh-5b.pt fresh-6.pt fresh-7.pt fresh-sink.pt fresh-early7.pt fresh-8.pt" PUSH="push-2.pt push-commands.pt push-new.pt push-old.pt push-3.pt push-4.pt"; bash mix_train.sh ${N}b "$2" "$T"; fi
