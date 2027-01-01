# The night after B's continuation: its averages at 300 and 450 steps by every measure, the 106, then attempts with 670. usage: night4.sh UNTIL(HHMM)      Pause and release as night3.sh.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh; UNTIL=$1; M=entity-sft-corrections-4-weaker-pull/training
over() { N=$(date +%H%M); [ "$N" -ge "$UNTIL" ] && [ "$N" -lt 2000 ]; }
ready() { while [ ! -e gallery-said-beside ]; do over && { say "the night ended"; exit 0; }; sleep 5; done; rm -f rollouts_off rollouts_finish rollouts_over rollouts_go collect_hold; }
quiet() { grep --line-buffered -v -E "objc|arning|WARN|Reducing|Loading|jitc"; }
again() { for try in 1 2 3 4; do ready; "$@" 2>&1 | quiet; [ "${PIPESTATUS[0]}" = 0 ] && return 0; done; say "GIVEN UP: $*"; }
count() { cat "rollouts-d$1/attempts.jsonl" 2>/dev/null | wc -l | tr -d ' '; }
size() { jq '[.[].place]|unique|length' "rollouts-d$1/starts.json" 2>/dev/null || echo 0; }
open() { [ -e "rollouts-d$1/starts.json" ] && [ ! -e "rollouts-d$1/ended" ] && [ "$(count $1)" -lt $(( $(size $1) * 97 / 100 )) ]; }
four() { [ -d "$E/sft-starts-4" ] && [ ! -e "$E/sft-starts-4/STOPPED" ] && [ -e server-4-is-up ]; }
choose() { for N in 11 12 13; do open $N && { echo $N; return; }; done; four && for N in 21 22 23 24 25 26; do open $N && { echo $N; return; }; done; for N in 14 15 16 17 18 19 20; do open $N && { echo $N; return; }; done; }
B450="B450=$M/averaged"; B300=; [ -e "$LEGO_ROOT/outputs/$M/kept/013333/averaged/model.pt" ] && [ -e "$LEGO_ROOT/outputs/$M/kept/013483" ] && B300="B300=$M/kept/013333/averaged"  # Ended early: then the last average is the one of 300 steps.
say "after B's continuation, until $UNTIL"; ready
if [ -z "${ONLY_PLAY:-}" ]; then
again $PY -W ignore score4.py scores-4.json $B450 $B300
$PY noise.py s670 | sed -n '/== B450/,$p'; say "SCORES OF B450"
old() { touch rollouts_go; bash validate.sh sft-eval-2 more-b; [ "$(cat validation/mb-old/attempts.jsonl 2>/dev/null | wc -l)" -ge 106 ]; }
for try in 1 2 3 4; do ready; old 2>&1 | quiet; [ "${PIPESTATUS[0]}" = 0 ] && break; done; say "106 OF B450"
again $PY -W ignore mirror.py score mirror-4.npz $B450 $B300
$PY mirror.py read mirror-4.npz s670; say "MIRROR OF B450"
again $PY -W ignore turn_split.py turn-split.npz B=test-150-B-weaker-pull/training/averaged $B450; say "ALL SCORED"
fi
declare -a tries; for N in $(seq 0 30); do tries[$N]=0; done
while ! over; do
  ready
  if [ -e unused-go ]; then  # Set by hand once the 106 and the control on the 90 speak for the new weights.
    touch rollouts_go; bash validate.sh sft-eval-2 more-b-unused 2>&1 | quiet
    [ -e gallery-said-beside ] && [ ! -e rollouts_off ] && { rm -f unused-go; say "UNUSED STARTS OF B450"; }
    continue
  fi
  if [ ! -e mean-done ]; then  # The coordinator's test of Dec 26, 05:42: 670 on the 106, several draws near the piece instead of one; two_peaks.py says mean or medoid by a rule fixed before.
    [ -e plans-as ] || $PY -W ignore two_peaks.py
    touch rollouts_go; export PLANS_NEAR=8 PLANS_AS=$(cat plans-as); bash validate.sh sft-eval-2 many-plans 2>&1 | quiet; unset PLANS_NEAR PLANS_AS
    [ "$(cat validation/r2-many/attempts.jsonl 2>/dev/null | wc -l)" -ge 106 ] && { touch mean-done; say "SEVERAL DRAWS SCORED"; }
    MANY=$(( ${MANY:-0} + 1 )); [ $MANY -ge 5 ] && { touch mean-done; say "GIVEN UP: several draws"; }
    continue
  fi
  N=$(choose); [ -n "$N" ] || { say "no starts left"; break; }
  tries[$N]=$(( ${tries[$N]} + 1 )); [ ${tries[$N]} -gt 3 ] && { say "block $N stays at $(count $N)"; touch rollouts-d$N/ended; continue; }
  say "block $N, $(count $N) of $(size $N) done"
  if [ $N -ge 21 ]; then SERVER=sft-starts-4 RECORDINGS="$LEGO_PLANNER/other-commands/new-starts/data" bash collect.sh $N $N $UNTIL; else bash collect.sh $N $N $UNTIL; fi
  [ -e gallery-said-beside ] || tries[$N]=$(( ${tries[$N]} - 1 ))
done
say "the night ended"
