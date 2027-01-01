# The night after the two tests: what the tests need first, then attempts with 670, and the scores of older weights only if time is left. usage: night3.sh UNTIL(HHMM)
# Runs only while gallery-said-beside is there, which nothing but my own hand creates. Pause: remove it, touch rollouts_off and rollouts_finish.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh; UNTIL=$1; X=entity-sft-corrections
A=test-150-A-without-near-turns/training/averaged B=test-150-B-weaker-pull/training/averaged
over() { N=$(date +%H%M); [ "$N" -ge "$UNTIL" ] && [ "$N" -lt 2000 ]; }
ready() { while [ ! -e gallery-said-beside ]; do over && { say "the night ended"; exit 0; }; sleep 5; done; rm -f rollouts_off rollouts_finish rollouts_over rollouts_go collect_hold; }
quiet() { grep --line-buffered -v -E "objc|arning|WARN|Reducing|Loading|jitc"; }
again() { for try in 1 2 3 4; do ready; "$@" 2>&1 | quiet; [ "${PIPESTATUS[0]}" = 0 ] && return 0; done; say "GIVEN UP: $*"; }  # What is finished stays.
count() { cat "rollouts-d$1/attempts.jsonl" 2>/dev/null | wc -l | tr -d ' '; }
size() { jq '[.[].place]|unique|length' "rollouts-d$1/starts.json" 2>/dev/null || echo 0; }
open() { [ -e "rollouts-d$1/starts.json" ] && [ ! -e "rollouts-d$1/ended" ] && [ "$(count $1)" -lt $(( $(size $1) * 97 / 100 )) ]; }
four() { [ -d "$E/sft-starts-4" ] && [ ! -e "$E/sft-starts-4/STOPPED" ] && [ -e server-4-is-up ]; }
choose() { for N in 11 12 13; do open $N && { echo $N; return; }; done; four && for N in 21 22 23 24 25 26; do open $N && { echo $N; return; }; done; for N in 14 15 16 17 18 19 20; do open $N && { echo $N; return; }; done; }
say "the night goes on, until $UNTIL"
ready
[ -e panels/mirror.pkl ] || $PY -W ignore mirror.py render 2>&1 | quiet  # CPU.
again $PY -W ignore mirror.py score mirror-4.npz s670=$X-2-same-model/training
$PY mirror.py read mirror-4.npz s670; say "670 ON THE MIRROR SET"
again $PY -W ignore score4.py scores-4.json B=$B A=$A
$PY noise.py s670; say "A AND B SCORED"
old() { touch rollouts_go; bash validate.sh sft-eval-2 test-b; [ "$(cat validation/tb-old/attempts.jsonl 2>/dev/null | wc -l)" -ge 106 ]; }
for try in 1 2 3 4; do ready; old 2>&1 | quiet; [ "${PIPESTATUS[0]}" = 0 ] && break; done
again env ONLY_LIE=1 $PY -W ignore score4.py lie-4.json s670=$X-2-same-model/training average4=$X-4/training/averaged A=$A B=$B
again $PY -W ignore mirror.py score mirror-4.npz B=$B A=$A
say "TESTS SCORED"
declare -a tries; for N in $(seq 0 30); do tries[$N]=0; done
while ! over; do
  ready; N=$(choose); [ -n "$N" ] || { say "no starts left"; break; }
  tries[$N]=$(( ${tries[$N]} + 1 )); [ ${tries[$N]} -gt 3 ] && { say "block $N stays at $(count $N)"; touch rollouts-d$N/ended; continue; }
  say "block $N, $(count $N) of $(size $N) done"
  if [ $N -ge 21 ]; then SERVER=sft-starts-4 RECORDINGS="$LEGO_PLANNER/other-commands/new-starts/data" bash collect.sh $N $N $UNTIL; else bash collect.sh $N $N $UNTIL; fi
  [ -e gallery-said-beside ] || tries[$N]=$(( ${tries[$N]} - 1 ))  # Paused for the Gallery: that was no failure.
done
over || again $PY -W ignore score4.py scores-4.json n12863=$X-2-same-model/training/kept/012863 s1000=$X-2-last-330/training k=original-entity-sft-256-k/training
say "the night ended"
