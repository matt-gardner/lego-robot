#!/bin/bash
# Beside a training: at every kept step, does the model still close where the winner does? Stops the run only if the file CLOSING-MAY-STOP exists (the check has caught R1), and it lies more than 10 points below the winner with a range that excludes 0. usage: closing_watch.sh RUN STEP ...
# Writes closing-RUN.txt; after a stop CLOSING-STOP-RUN holds the last good weights below outputs, or 'none'.
cd "$(dirname "$0")"; . ./env.sh; N=$1; shift; T="$LEGO_ROOT/outputs/$N/training"; GOOD=none; rm -f "CLOSING-STOP-$N"
for STEP in "$@"; do
  M="kept/$(printf %06d "$STEP")/averaged"; until [ -e "$T/$M/model.pt" ] && [ -e "$T/$M/metadata.json" ]; do [ -e "$T/STOP" ] && exit; sleep 5; done; sleep 10
  say "step $STEP" >> "closing-$N.txt"; "$PY" -W ignore closing_check.py play winner=clean-corrections/training/averaged new=$N/training/$M 2>/dev/null >> "closing-$N.txt"
  CHANGE=$(tail -1 "closing-$N.txt" | "$PY" -c "import json,sys; print(json.loads(sys.stdin.read())['hand turned right']['new']['change'])") || { say "NO RESULT at $STEP"; continue; }
  say "closing at step $STEP: $CHANGE points against the winner"
  if [ -e CLOSING-MAY-STOP ] && tail -1 "closing-$N.txt" | "$PY" -c "import json,sys; r=json.loads(sys.stdin.read())['hand turned right']['new']; sys.exit(not (r['change'] < -10 and r['range'][1] < 0))"; then echo "$GOOD" > "CLOSING-STOP-$N"; echo "closes $CHANGE points less often than the winner" > "$T/STOP"; say "STOPPED, last good: $GOOD"; exit; fi
  GOOD="$N/training/$M"
done
