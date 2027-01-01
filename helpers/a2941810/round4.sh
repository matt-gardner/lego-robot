# Round four with its guard. usage: FROM=<folder below outputs> NAME=<staged folder> round4.sh       needs the files coordinator-said-go and gallery-said-free
# 40 GB only while the Gallery is paused with its memory released; the guard goes to 32 GB when swap grows by 500 MB (coordinator, Dec 25, 20:45).
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh; : ${NAME:?} ${FROM:?}; export NAME FROM; O="$LEGO_ROOT/outputs/$NAME"
for f in coordinator-said-go gallery-said-free; do [ -e "$f" ] || { say "missing: $f"; exit 1; }; done
pgrep -f "^[^ ]*python[^ ]* .*(rollouts.py play|validate.py play|so101.train_entity_sim|rehearse_round.py)" > /dev/null && { say "a player, trainer or rehearsal is still running"; exit 1; }
say "begins $NAME, $(memory_pressure | awk '/free percentage/{print $NF}') free"
$PY -W ignore guard.py "$O" 40 memory-4.jsonl & G=$!
bash launch6.sh run 2>&1 | grep --line-buffered -v -e objc -e validation_member; say "ended with status ${PIPESTATUS[0]}"
sleep 6; kill $G 2>/dev/null; rm -f gallery-said-free
