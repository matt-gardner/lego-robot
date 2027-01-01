# One after the other, once the Gallery has removed rollouts_off: picture check, push swap (coordinator's GO, Matt's message 2832e424), player with run k. Log: next_jobs.log
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; cd $W
free() { while [ -e $W/rollouts_off ] || [ -e $W/guest_off ] || [ -e $W/rollouts_over ]; do sleep 5; done; }
free; say "picture check"; nice -n 5 $PY -W ignore picture_check.py --render; say "picture check ended, status $?"
free; say "push swap"; nice -n 5 $PY -W ignore push-swap/swap.py "$D/data" run GO; say "push swap ended, status $?"
free; say "player with k"; export SLOTS=24 WORKERS=1 MOST=8 LIMIT=11 WEIGHTS=original-entity-sft-256-k/training; bash $W/rollouts.sh rollouts-2 rollouts-k >> $W/rollouts-k.log 2>&1; say "player ended"
