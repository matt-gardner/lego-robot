# The rest of the night, in place of night.sh: the second scoring, then attempts with 670. Every block is chosen when the one before has ended: 11-13, then the new starts (21 and later) once their server runs, else 14-20. usage: night2.sh UNTIL(HHMM)
# Waits for gallery-said-beside. Pause: remove it, touch rollouts_off and rollouts_finish; it goes on where it was once the file is back.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh; UNTIL=$1; X=entity-sft-corrections
over() { N=$(date +%H%M); [ "$N" -ge "$UNTIL" ] && [ "$N" -lt 2000 ]; }
ready() { while [ ! -e gallery-said-beside ]; do over && { say "the night ended"; exit 0; }; sleep 5; done; rm -f rollouts_off rollouts_finish rollouts_over rollouts_go collect_hold; }
count() { cat "rollouts-d$1/attempts.jsonl" 2>/dev/null | wc -l | tr -d ' '; }
size() { jq '[.[].place]|unique|length' "rollouts-d$1/starts.json" 2>/dev/null || echo 0; }
open() { [ -e "rollouts-d$1/starts.json" ] && [ ! -e "rollouts-d$1/ended" ] && [ "$(count $1)" -lt $(( $(size $1) * 97 / 100 )) ]; }
four() { [ -d "$E/sft-starts-4" ] && [ ! -e "$E/sft-starts-4/STOPPED" ] && [ -e server-4-is-up ]; }
choose() { for N in 11 12 13; do open $N && { echo $N; return; }; done; four && for N in 21 22 23 24 25 26 27 28; do open $N && { echo $N; return; }; done; for N in 14 15 16 17 18 19 20; do open $N && { echo $N; return; }; done; }
say "the night goes on, until $UNTIL"
for try in 1 2 3; do
  ready; $PY -W ignore score4.py scores-4.json s1000=$X-2-last-330/training averageA=$X-2-average-670-750-1000 average3=$X-3-image/training/averaged k=original-entity-sft-256-k/training 2>&1 | grep --line-buffered -v -E "objc|arning|WARN|Reducing|Loading|jitc"
  [ "${PIPESTATUS[0]}" = 0 ] && break
done
declare -a tries; for N in $(seq 0 30); do tries[$N]=0; done
while ! over; do
  ready; N=$(choose); [ -n "$N" ] || { say "no starts left"; break; }
  tries[$N]=$(( ${tries[$N]} + 1 )); [ ${tries[$N]} -gt 3 ] && { say "block $N stays at $(count $N)"; touch rollouts-d$N/ended; continue; }
  say "block $N, $(count $N) of $(size $N) done"
  if [ $N -ge 21 ]; then SERVER=sft-starts-4 RECORDINGS="$LEGO_PLANNER/other-commands/new-starts/data" bash collect.sh $N $N $UNTIL; else bash collect.sh $N $N $UNTIL; fi
  [ -e gallery-said-beside ] || tries[$N]=$(( ${tries[$N]} - 1 ))  # Paused for the Gallery: that was no failure.
done
say "the night ended"
