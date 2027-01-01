#!/bin/bash
# Beside R4's training, at every kept step: does it follow the lie on unseen piles, and does it still close and stay where the hand is right? usage: turn_watch.sh RUN STEP ...
# Guard fixed before the run (coordinator, 06:15Z): at the first step the run stops if the planned turn on the 157 well-turned states passes 2.3 degrees.
cd "$(dirname "$0")"; . ./env.sh; N=$1; shift; T="$LEGO_ROOT/outputs/$N/training"; FIRST=$1
for STEP in "$@"; do
  M="kept/$(printf %06d "$STEP")/averaged"; until [ -e "$T/$M/model.pt" ] && [ -e "$T/$M/metadata.json" ]; do [ -e "$T/STOP" ] && exit; sleep 5; done; sleep 10
  say "step $STEP" >> "closing-$N.txt"; "$PY" -W ignore closing_check.py play winner=clean-corrections/training/averaged new=$N/training/$M 2>/dev/null >> "closing-$N.txt"
  tail -1 "closing-$N.txt" | "$PY" -c "import json,sys; r=json.loads(sys.stdin.read())['hand turned right']['new']; print('step $STEP: closes', r['closes'], 'of', r['states'], '(winner 134), planned turn', r['roll_ahead_abs'], 'degrees (winner 1.1)'); sys.exit(r['roll_ahead_abs'] > 2.3)"; WORSE=$?
  MOST='{"T near": 120, "U turned": 160, "V turned": 120, "V same": 120}' "$PY" -W ignore lie_probe.py plans "$N-$STEP=$N/training/$M" mps 'U turned' 'V turned' 'V same' 2>/dev/null | tail -1; "$PY" -W ignore lie_probe.py report "$N-$STEP" 2>/dev/null
  [ "$STEP" = "$FIRST" ] && [ "$WORSE" = 1 ] && { echo "planned turn over 2.3 degrees where the hand is right" > "$T/STOP"; say "STOPPED by the guard"; exit; }
done
say "WATCH DONE"
