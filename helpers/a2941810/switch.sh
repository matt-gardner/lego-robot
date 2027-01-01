#!/bin/bash
# The 08Z change of the night run in one go, so that the GPU is never idle: after the half-way 106 the final set N, the run saves and ends, one small real RL cycle, the run goes on with the new set. usage: switch.sh N
cd "$(dirname "$0")"; . ./env.sh; N=$1; O="$LEGO_ROOT/outputs/night-1"
until grep -q -e "TEST DONE" -e "no weights" -e "ended before" night-106-1200.log 2>/dev/null; do sleep 2; done; say "the 106 is over, builds rl$N"
bash build_next.sh "$N" > "build-next-$N.log" 2>&1; grep -v "sets:" "build-next-$N.log" | cut -c1-900
grep -q "refused {}" "build-next-$N.log" && grep -q "IN OPTIONS rl$N" "build-next-$N.log" || say "SET rl$N NOT USED"
S=$(grep -o "CORRECTIONS=round-rl[0-9]*" rl-options.sh | cut -d= -f2); say "goes on with $S"
B=$(grep -c "NIGHT RUN OVER" night-1.log); touch "$O/END" "$O/STOP"
for i in $(seq 1 200); do [ "$(grep -c "NIGHT RUN OVER" night-1.log)" -gt "$B" ] && break; sleep 3; done; sleep 3; say "the run has ended: $(tail -1 "$O/log.jsonl" | jq -c '{step,mean:.panel_mean.closes_on_time,turn:.panel_mean.turn_share}')"
while pgrep -f "^[^ ]*/venv/bin/python .*lessons.py " > /dev/null; do sleep 3; done
bash rl_dry.sh night-1/weights-1200-mean "$S" > rl-dry-result.log 2>&1 & D=$!
for i in $(seq 1 1000); do kill -0 $D 2>/dev/null || break; sleep 2; done  # At most ~33 minutes.
if kill -0 $D 2>/dev/null; then P=$(pgrep -f "^[^ ]*/venv/bin/python .*rl_sft.py .*/rl-dry "); say "RL CYCLE TOO LONG, ends it: $P"; [ -n "$P" ] && kill $P; sleep 20; fi
cat rl-dry-result.log | cut -c1-1500; say "the night run goes on"
exec bash night_run.sh night-1 lessons-1/weights-500-mean "2026-12-30 14:00"
