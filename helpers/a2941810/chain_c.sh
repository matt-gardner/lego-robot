#!/bin/bash
# As soon as the set is built (PID of build_next.sh): ends the plays gently, then trains. usage: chain_c.sh BUILD-PID SET(rl51) NAME WEIGHTS "UNTIL UTC"
cd "$(dirname "$0")"; . ./env.sh
while kill -0 "$1" 2>/dev/null; do sleep 3; done
{ grep -q "checked:.*refused {}" "build-$2.log" || grep -q "refused {.its correction entry names no weights.: [0-9]*}" "build-$2.log"; } && grep -q "LEAK CHECK.*OK, none" "build-$2.log" && grep -q "CORRECTIONS=round-$2" rl-options.sh && [ "$(jq -r .set wrong-keys.json)" = "round-$2" ] || { say "SET NOT GOOD, no training"; exit 1; }
if pgrep -f "validate.py play" > /dev/null || pgrep -f "loop_play.sh" > /dev/null; then say "ends the plays"; touch rollouts_finish; for i in $(seq 100); do pgrep -f "validate.py play" > /dev/null || pgrep -f "loop_play.sh" > /dev/null || break; [ -e rollouts_finish ] || { pgrep -f "validate.py play" > /dev/null && touch rollouts_finish; }; sleep 4; done; fi
pgrep -f "validate.py play" > /dev/null && { say "a play still runs, no training"; exit 1; }
exec bash train_c.sh "$3" "$4" "$5"
