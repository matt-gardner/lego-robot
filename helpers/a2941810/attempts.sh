# The 128 attempts beside the Gallery. usage: attempts.sh SERVER. May be stopped and started again with the same server; finished attempts stay.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; S="$E/$1"; O="$S/report"
[ "$(cat "$D/.lego-data-root" 2>/dev/null)" = "lego-robot-data on App Storage" ] || { say "$D is not marked as the data root"; exit 1; }
pgrep -f "^[^ ]*python[^ ]* .*(train_rl.py|so101.train_entity_sim|attempts.py play)" > /dev/null && { say "a trainer or this job is running already"; exit 1; }
[ ! -e "$S/STOPPED" ] || { say "the server has ended"; exit 1; }
[ -e "$O/starts.json" ] || $PY -W ignore $W/attempts.py choose "$O" || exit 1
cd $W; nice -n 5 $PY -W ignore $W/attempts.py play "$O" "$S"; say "attempts ended, status $?"; chmod -R a+rX "$O"
