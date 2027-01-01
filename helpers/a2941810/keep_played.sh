#!/bin/bash
# Keeps a clone (no space of its own on APFS) of each cycle's played.pt before the trainer deletes it: for "did the winners become likelier" (262ce8a1, Jan 1 20:1xZ). Reads and writes nothing else.
# usage: keep_played.sh RUN-FOLDER TARGET-FOLDER LAST-CYCLE      ends by itself once LAST-CYCLE is kept, or with the file keep-played-stop
R=$1; T=$2; mkdir -p "$T"; cd "$(dirname "$0")"
while [ ! -e "$T/played-$3.pt" ] && [ ! -e keep-played-stop ]; do
  n=$(( $( [ -s "$R/log.jsonl" ] && tail -1 "$R/log.jsonl" | jq .update || echo 0) + 1 ))  # The cycle that is not learned yet.
  if [ -s "$R/played.pt" ] && [ ! -e "$T/played-$n.pt" ]; then
    cp -c "$R/played.pt" "$T/part" && mv "$T/part" "$T/played-$n.pt" && echo "$(date -u +%H:%M:%S) kept cycle $n"
  fi
  sleep 10
done
echo "$(date -u +%H:%M:%S) over"
