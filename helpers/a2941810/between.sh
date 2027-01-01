# Between the pushes and the second scoring of night.sh, which waits while gallery-said-beside is away: the turn split and the neighbouring checkpoint. usage: between.sh
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh
until grep -q "=== r2-push" night.log; do sleep 3; done
rm -f gallery-said-beside; say "holds the queue after the pushes"
while pgrep -f "^[^ ]*python[^ ]* .*(rollouts.py play|validate.py play|score4.py|so101.train_entity_sim)" > /dev/null; do sleep 2; done
S=entity-sft-corrections
for try in 1 2 3; do
  $PY -W ignore turn_split.py turn-split.npz s670=$S-2-same-model/training average4=$S-4/training/averaged raw4=$S-4/training average3=$S-3-image/training/averaged k=original-entity-sft-256-k/training 2>&1 | grep --line-buffered -v -E "objc|arning|WARN|Reducing|Loading"
  [ "${PIPESTATUS[0]}" = 0 ] && break; [ -e rollouts_off ] && exit 1; sleep 30
done
$PY -W ignore score4.py scores-4.json n12863=$S-2-same-model/training/kept/012863 2>&1 | grep --line-buffered -v -E "objc|arning|WARN|Reducing|Loading"
touch gallery-said-beside; say "the queue goes on"
