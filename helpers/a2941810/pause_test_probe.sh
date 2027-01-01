#!/bin/bash
# After the first round of plays of a loop: save, stop, test the parallel plays (they come first, Matt Dec 31), then the reader check. usage: pause_test_probe.sh LOOP-NAME WEIGHTS PID-OF-ITS-SHELL
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/$1"
while ! grep -q "PLAYED {" "$1.log"; do
  grep -q -e "PLAYS FAILED" -e "NO PLAYS" -e "NIGHT GIVES UP" "$1.log" && { say "NO FIRST ROUND: $(grep -e 'PLAYS FAILED' -e 'NO PLAYS' -e 'GIVES UP' "$1.log" | tail -1 | cut -c1-300)"; exit 1; }
  kill -0 "$3" 2>/dev/null || { say "THE LOOP HAS ENDED BY ITSELF"; exit 1; }
  sleep 5
done
say "FIRST ROUND OVER, pausing"; touch "$O/END" "$O/STOP"
while kill -0 "$3" 2>/dev/null; do sleep 3; done
[ -s "$O/state.pt" ] && say "SAVED $(ls -la "$O/state.pt" | awk '{print $5, $8}') after step $(tail -1 "$O/log.jsonl" | jq .step)" || say "NO STATE SAVED"
say "TEST OF THE PARALLEL PLAYS"; bash test_steady.sh loop-rc6-1 "$2" "$(basename "$(ls -Sd loop-live-*.json | tail -1)" .json)" 2>&1 | tee test-steady.log
say "READER CHECK"; bash why_c1.sh "$2" probe; say "PROBE OVER"
