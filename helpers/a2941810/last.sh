# After the late places: 100 more attempts of the new weights on other training piles (attempts-5; left out if the file no_attempts_5 exists), then the 106 with 1.0 s of each plan, new and k.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; cd $W
while pgrep -f "bash .*(night-2|late|validate).sh" > /dev/null; do sleep 10; done
[ -e rollouts_finish ] && { say "asked to end"; exit 0; }
if [ ! -e no_attempts_5 ]; then
  ( while sleep 4; do f=$(memory_pressure | awk '/free percentage/{print $NF+0}'); [ "$f" -lt 30 ] && [ ! -e rollouts_off ] && { say "only $f% free: gives everything back"; touch rollouts_off; }; done ) & G=$!; trap 'kill $G 2>/dev/null' EXIT
  say "=== attempts-5"; cp rollouts-late-k/client.json rollouts-late-k/server.json rollouts-m/
  $PY deliver.py 100 rollouts-m attempts-5 > deliver-5.log 2>&1 & D5=$!
  CODE=/Users/matt/lego-robot-play SLOTS=24 WORKERS=1 MOST=8 LIMIT=11 KEEP=1 WEIGHTS=entity-sft-corrections-1/training/kept/012363 bash rollouts.sh sft-starts-1 rollouts-m 2>&1 | grep --line-buffered -v objc
  wait $D5; cat deliver-5.log; kill $G
fi
[ -e rollouts_finish ] && { say "asked to end"; exit 0; }
bash validate.sh sft-eval-1 push longer106 view
say "ALL ENDED"
