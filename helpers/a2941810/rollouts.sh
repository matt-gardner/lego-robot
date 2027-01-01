# Rollouts of all commands. usage: rollouts.sh SERVER. Loads nothing on the GPU before the file rollouts_go exists; rollouts_off gives everything back. Finished attempts stay.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; S="$E/$1"; O="$W/${2:-$1}"
[ "$(cat "$D/.lego-data-root" 2>/dev/null)" = "lego-robot-data on App Storage" ] || { say "$D is not marked as the data root"; exit 1; }
pgrep -f "^[^ ]*python[^ ]* .*(train_rl.py|so101.train_entity_sim|attempts.py play|rollouts.py play)" > /dev/null && { say "a trainer or this job is running already"; exit 1; }
[ ! -e "$S/STOPPED" ] || { say "the server has ended"; exit 1; }
cd $W; nice -n 5 $PY -W ignore rollouts.py play "$O" "$S"; say "rollouts ended, status $?"
