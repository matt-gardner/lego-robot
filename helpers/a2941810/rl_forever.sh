#!/bin/bash
# Keeps the RL run going by itself. usage: rl_forever.sh [PID to wait for first]
# touch OUT/STOP: ends after the update and begins again with rl-options.sh as it is then. touch rl-HOLD as well: stays off. Heat or sleep (THERMAL-STOP): stays off.
# After an error it begins again from the saved state; the second time in a row from the state before that; after three without a finished update it gives up.
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/rl-sft-2"; mkdir -p "$O"
updates() { [ -s "$O/log.jsonl" ] || { echo 0; return; }; tail -1 "$O/log.jsonl" | "$PY" -c "import json,sys; print(json.loads(sys.stdin.read())['update'])"; }
while [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; do sleep 1; done
FAILS=0
while true; do
  [ -e THERMAL-STOP ] && { say "RL STAYS OFF: $(cat THERMAL-STOP)" | tee -a rl-forever.log; exit 1; }
  [ -e rl-HOLD ] && { say "RL HELD" | tee -a rl-forever.log; exit 0; }
  [ "$(df -g "$O" | tail -1 | awk '{print $4}')" -lt 40 ] && { say "RL STAYS OFF: disk nearly full" | tee -a rl-forever.log; exit 1; }
  B=$(updates); . ./rl-options.sh
  [ -z "$SERVER" ] && { [ -z "${WAITS:-}" ] && say "waits for a living server" | tee -a rl-forever.log; WAITS=1; sleep 3; continue; }
  WAITS=
  say "begins after update $B, $SERVER, OVERLAP=$OVERLAP $CORRECTIONS, failures in a row $FAILS" | tee -a rl-forever.log
  bash rl_run.sh 100000 20
  A=$(updates)
  if [ "$A" -gt "$B" ] || [ -e "$O/STOP" ]; then FAILS=0
  elif [ -e "$E/$SERVER/STOPPED" ]; then say "THE SERVER $SERVER ENDED: $(head -c 200 "$E/$SERVER/STOPPED")" | tee -a rl-forever.log
  else
    FAILS=$((FAILS + 1)); say "ENDED WITHOUT A FINISHED UPDATE ($FAILS in a row): $(grep -v '^$' rl-sft-2.log | tail -3 | cut -c1-300)" | tee -a rl-forever.log
    [ $FAILS -ge 3 ] && { say "RL GIVES UP" | tee -a rl-forever.log; exit 1; }
    [ $FAILS -eq 2 ] && [ -e "$O/state-previous.pt" ] && { mv "$O/state.pt" "$O/state-failed.pt"; cp "$O/state-previous.pt" "$O/state.pt"; say "goes back one state" | tee -a rl-forever.log; }
  fi
  sleep 10
done
