# After the night's blocks: the 27 late places on training piles, new weights and k with the same noise, on the server sft-starts-1.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; cd $W
while pgrep -f "bash .*(night-2|validate).sh" > /dev/null; do sleep 10; done
[ -e rollouts_finish ] && { say "asked to end"; exit 0; }
( while sleep 4; do f=$(memory_pressure | awk '/free percentage/{print $NF+0}'); [ "$f" -lt 30 ] && [ ! -e rollouts_off ] && { say "only $f% free: gives everything back"; touch rollouts_off; }; done ) & G=$!; trap 'kill $G 2>/dev/null' EXIT
export CODE=/Users/matt/lego-robot-play SLOTS=24 WORKERS=1 MOST=8 LIMIT=11
say "=== late places, new weights"; KEEP=1 WEIGHTS=entity-sft-corrections-1/training/kept/012363 bash rollouts.sh sft-starts-1 rollouts-late-new 2>&1 | grep --line-buffered -v objc
cp rollouts-late-new/client.json rollouts-late-new/server.json rollouts-late-k/  # The server goes on counting.
say "=== late places, k"; KEEP=1 WEIGHTS=original-entity-sft-256-k/training bash rollouts.sh sft-starts-1 rollouts-late-k 2>&1 | grep --line-buffered -v objc
say "LATE PLACES ENDED"
