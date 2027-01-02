#!/bin/bash
# Keeps the tries of the next updates of grpo-2 with the weights that played them, for the split-half measure (262ce8a1, Jan 2 03:1xZ): the trainer deletes them after learning.
# Hard links, so nothing is copied; the trainer replaces its files, it never writes into them. usage: keep_played.sh UPDATE ...    ends by itself; or: touch keep-played-stop
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/grpo-2"; K="$O/split-half"; mkdir -p "$K"; rm -f keep-played-stop
for U in "$@"; do
  while [ ! -e "$K/played-$U.pt" ]; do [ -e keep-played-stop ] && exit 0
    N=$(tail -1 "$O/log.jsonl" | jq .update); [ "$N" -ge "$U" ] && { echo "update $U was missed"; break; }
    # Between the saving of an update and its log line state.pt is already the next one; then played.pt is gone or going, so the number is checked afterwards by the measure itself.
    [ "$N" = $((U - 1)) ] && [ ! -e "$K/state-$N.pt" ] && ln "$O/state.pt" "$K/state-$N.pt"
    [ "$N" = $((U - 1)) ] && [ -e "$O/played.pt" ] && ln "$O/played.pt" "$K/played-$U.pt" && echo "$(date -u +%T) kept $U"
    sleep 3; done; done
