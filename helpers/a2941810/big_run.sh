# The big run with its guard. usage: big_run.sh NAME(folder below outputs) LIMIT-GB      needs coordinator-said-go and gallery-said-free, both fresh
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh; NAME=$1 LIMIT=$2; O="$LEGO_ROOT/outputs/$NAME"
for f in coordinator-said-go gallery-said-free; do [ -e "$f" ] || { say "missing: $f"; exit 1; }; done
pgrep -f "^[^ ]*python[^ ]* .*(rollouts.py play|validate.py play|so101.train_entity_sim|_cpu.py score)" > /dev/null && { say "a player, scorer or trainer is still running"; exit 1; }
. ./big-settings.sh 32
FREE=$(memory_pressure | awk '/free percentage/{print $NF}'); say "begins $NAME, $FREE free, limit $LIMIT GB, $(vm_stat | awk '/page size/{p=$8} /Pages (free|inactive|speculative|purgeable)/{gsub("\\.","",$NF); s+=$NF} END{printf "%.0f GB free or quickly freed", s*p/1e9}')"
$PY -W ignore guard.py "$O" "$LIMIT" "memory-$NAME.jsonl" & G=$!
NAME=$NAME bash launch7.sh run 2>&1 | grep --line-buffered -v -e objc -e validation_member; say "ended with status ${PIPESTATUS[0]}"
sleep 6; kill $G 2>/dev/null; rm -f gallery-said-free coordinator-said-go
