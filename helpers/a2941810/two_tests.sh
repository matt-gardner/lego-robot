# Two short tests from 670, one after the other, each ended after its scoring at step 13,183; the rate falls as in round four. usage: two_tests.sh      needs coordinator-said-go and gallery-said-free
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh
for f in coordinator-said-go gallery-said-free; do [ -e $f ] || { say "missing: $f"; exit 1; }; done
[ $# -ge 1 ] || { say "name the tests, the more important one first"; exit 1; }
for N in "$@"; do
  T="$LEGO_ROOT/outputs/$N/training"; [ -e gallery-wants-gpu ] && { say "the Gallery wants the GPU: $N is not begun"; break; }
  [ -e "$T/STOP" ] && { say "$N has a STOP file already"; exit 1; }
  touch gallery-said-free
  # The weights are saved before they are scored, and STOP is looked at before each step: so it is scored, then it ends.
  ( until [ -s "$T/kept/013183/averaged/metadata.json" ]; do sleep 1; done; touch "$T/STOP"; say "$N: saved at 13,183, ends after its scoring" ) & S=$!
  FROM=entity-sft-corrections-2-same-model NAME=$N bash round4.sh; kill $S 2>/dev/null
  mv memory-4.jsonl "memory-$N.jsonl"
  $PY wait_score.py $N 99 999999 2>&1
done
rm -f gallery-said-free coordinator-said-go; say "BOTH ENDED, $(memory_pressure | awk '/free percentage/{print $NF}') free"
