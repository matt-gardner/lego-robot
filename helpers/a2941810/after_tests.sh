# After tests D and C: the 106 of each, then four-seed scores, hand error in mm, mirror set. usage: after_tests.sh UNTIL(HHMM) SHORTNAME=FOLDER...      Pause and release as night4.sh.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh; UNTIL=$1; shift
over() { N=$(date +%H%M); [ "$N" -ge "$UNTIL" ]; }
ready() { while [ ! -e gallery-said-beside ]; do over && { say "the time is over"; exit 0; }; sleep 5; done; rm -f rollouts_off rollouts_finish rollouts_over rollouts_go collect_hold; }
quiet() { grep --line-buffered -v -E "objc|arning|WARN|Reducing|Loading|jitc"; }
again() { for try in 1 2 3 4; do ready; "$@" 2>&1 | quiet; [ "${PIPESTATUS[0]}" = 0 ] && return 0; done; say "GIVEN UP: $*"; }
count() { cat "validation/$1-old/attempts.jsonl" 2>/dev/null | wc -l; }
PAIRS=(); for part in "$@"; do PAIRS+=("${part%%=*}=${part#*=}/training/averaged"); done
say "after the tests: $*"; ready
for part in "$@"; do
  A=${part%%=*}
  for try in 1 2 3 4; do ready; touch rollouts_go; SHORT=${part#*=} AS=$A bash validate.sh sft-eval-2 short-test 2>&1 | quiet; [ "$(count $A)" -ge 106 ] && break; done; say "106 OF $A"
done
again $PY -W ignore closing.py score closing-4.npz "${PAIRS[@]}"; $PY -W ignore closing.py read closing-4.npz s670 | grep -v "jaw change"; say "CLOSING OF THE TESTS"
again $PY -W ignore score4.py scores-4.json "${PAIRS[@]}"; $PY noise.py s670 | sed -n "/== ${1%%=*},/,\$p"; say "SCORES OF THE TESTS"
again $PY -W ignore turn_split.py turn-split.npz "${PAIRS[@]}"; $PY -W ignore hand_split.py s670; say "HAND ERROR OF THE TESTS"
again $PY -W ignore mirror.py score mirror-4.npz "${PAIRS[@]}"; $PY mirror.py read mirror-4.npz s670; say "TESTS DONE"
