#!/bin/bash
# turn-mix-6 as block_mix6.sh sets it, everything rendered and checked already. usage: again_mix6.sh TRAIN-UNTIL
cd "$(dirname "$0")"; . ./env.sh
ALL=(); for f in turning-turns-round9 early-turns-round9 turning-turns-replace-2 early-turns-replace-2 turning-round8 turning-round5 turning-round6 turning-new turning-old shut-turns-replace early-turns-replace shut-turns-round8 early-turns-round8 shut-round6 shut-round5 shut-new shut-old near-old near-new near-round5 near-round6 mid-round5 early-round6 early-round5 early-new early-old; do [ -e $f.pkl ] && ALL+=($f.pkl) || say "MISSING $f"; done
for f in push-2 push-commands push-new push-old fresh-5b fresh-6 fresh-7; do [ -e $f.pt ] || say "MISSING $f"; done
export PUSH="push-2.pt push-commands.pt push-new.pt push-old.pt" PUSH_GROUPS="$(cat push-groups-push-*.json | jq -cs 'add // []')"
export REPLACES="list-turns-replace.json list-turns-replace-2.json" FRESH="fresh-5b.pt fresh-6.pt fresh-7.pt" SCRIPT=fast_mix2.py START="$LEGO_ROOT/outputs/turn-mix-5/state.pt" LEAVE_OUT=leave-out-stored.json SEED=17 HOLD=.5 SCENES=8 WITH_STAY=7 SMALLS=4 SMALL="round5-list.json round6-list.json list-turns-replace.json list-turns-round8.json list-turns-round9.json list-turns-replace-2.json" CLOSINGS=5 FASTS=4 NEARS=2 EARLYS=4 MIDDLES=6 PUSHES=2 MIXED=1 FRESHES=10 FRESH_WEIGHT=.3 NEAR="${ALL[*]}"
bash mix_train.sh turn-mix-6 "$1" "turns-new.pkl turns-round5.pkl turns-round6.pkl turns-replace.pkl turns-round8.pkl turns-round9.pkl turns-replace-2.pkl"
