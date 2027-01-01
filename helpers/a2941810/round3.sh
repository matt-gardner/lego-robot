# The round itself with its guard, then the measuring. usage: NAME=<staged folder> round3.sh       needs the files coordinator-said-go and gallery-said-free
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh; : ${NAME:?}; export NAME; O="$LEGO_ROOT/outputs/$NAME"
pgrep -f "^[^ ]*python[^ ]* .*(rollouts.py play|validate.py play|so101.train_entity_sim|rehearse_round.py)" > /dev/null && { say "a player, trainer or rehearsal is still running"; exit 1; }
say "begins $NAME, $(memory_pressure | awk '/free percentage/{print $NF}') free"
$PY -W ignore guard.py "$O" 32 memory-3.jsonl & G=$!
bash launch4.sh run 2>&1 | grep --line-buffered -v -e objc -e validation_member; say "ended with status ${PIPESTATUS[0]}"
sleep 6; kill $G 2>/dev/null; rm -f gallery-said-free
