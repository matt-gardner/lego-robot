#!/bin/bash
# Stops grpo-2 after update LAST, asks in the pause whether the new trainer (so101.grpo) makes the same update as the old one, and goes on: with the new trainer if it does, else with the old one (which then has the guard against hung render workers).
# usage: grpo2_change.sh LAST SERVER ENGINE-SHA256
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/grpo-2"; G="$CODES/code-closing"; updates() { tail -1 "$O/log.jsonl" | jq .update; }
until [ "$(updates)" -ge $(( $1 - 1 )) ]; do sleep 3; done
touch "$O/STOP"; say "stops after update $(( $(updates) + 1 ))"
while pgrep -f "^bash grpo2.sh" > /dev/null; do sleep 3; done
[ "$(updates)" -ge "$1" ] || { say "ended at update $(updates), not as planned: no start"; exit 1; }
[ -e rl-HOLD ] && { say "a guard holds it: no start"; exit 1; }; [ -e THERMAL-STOP ] && { say "heat: no start"; exit 1; }
rm -f "$O/STOP"
PYTHONPATH="$G/src" $PY -W ignore same_update.py "$G/configs/grpo-2.toml" 2>&1 | grep -v -e objc > same-update.log; cat same-update.log
if $PY - <<'E'
import re
text = open('same-update.log').read()
far = [float(x) for x in re.findall(r'differs from the old result by (\S+) of the step', text)]
raise SystemExit(not (len(far) == 2 and max(far) < .02 and 'these: True' in text and 'the same: True' in text))
E
then mkdir -p "$O-before-change"; ln -f "$O/state.pt" "$O-before-change/state.pt"; cp "$O/log.jsonl" "$O-before-change/"; say "SAME UPDATE: goes on with the new trainer after update $(updates)"; exec bash grpo_run.sh grpo-2
else say "NOT THE SAME UPDATE: goes on with the old trainer after update $(updates)"; exec bash grpo2.sh "$2" "$3"; fi
