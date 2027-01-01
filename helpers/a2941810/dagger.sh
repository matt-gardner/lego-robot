# One block of fresh attempts for planner corrections (training piles). usage: dagger.sh BLOCK MINUTES [SERVER]     Resumable: finished attempts stay, the same command goes on where it was.
# Stops at the end of the minutes, below 30% free memory, at +500 MB swap, above 11 GB, or at the file rollouts_off.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; cd $W; N=$1; MIN=$2; S=${3:-${SERVER:-sft-starts-3}}; O=rollouts-d$N
[ -e $O/starts.json ] || { say "no starts for block $N"; exit 1; }
[ -e rollouts_off ] && { say "rollouts_off is there"; exit 1; }
pgrep -f "^[^ ]*python[^ ]* .*(validate.py play|rollouts.py play|so101.train_entity_sim)" > /dev/null && { say "a player or trainer is running"; exit 3; }
rm -f rollouts_finish rollouts_over; touch rollouts_go; T0=$(date +%s); H0=$(cat $O/attempts.jsonl 2>/dev/null | wc -l)
( while sleep 4; do f=$(memory_pressure | awk '/free percentage/{print $NF+0}'); [ "$f" -lt 30 ] && [ ! -e rollouts_off ] && { say "only $f% free: gives everything back"; touch rollouts_off; }
  [ -e rollouts_over ] && touch rollouts_finish
  [ $(( $(date +%s) - T0 )) -ge $((MIN * 60)) ] && [ ! -e rollouts_finish ] && { say "time is up"; touch rollouts_finish; }
  [ $(( $(date +%s) - T0 )) -ge $((MIN * 60 + 75)) ] && { for P in $(pgrep -P "$(cat .player-pid)"); do case "$(ps -p $P -o command=)" in *"python"*" rollouts.py play $W/$O "*) pgrep -P $P >> .dagger-children; kill $P;; esac; done; break; }; done ) & G=$!; trap 'kill $G 2>/dev/null' EXIT; rm -f .dagger-children
$PY deliver.py 100 $O attempts-$N > deliver-$N.log 2>&1 &
CODE=${CODE:-/Users/matt/lego-robot-play} SLOTS=24 WORKERS=1 MOST=8 LIMIT=11 KEEP=1 SEED=$((60000 + 1000 * N)) WEIGHTS=${WEIGHTS:-entity-sft-corrections-2-same-model/training} bash rollouts.sh $S $O > .dagger-raw.log 2>&1 & echo $! > .player-pid; wait $!  # No pipe: a render process that outlives its parent would hold it open.
grep -v "objc\|RuntimeWarning\|^  [a-z].*@" .dagger-raw.log; for p in $(cat .dagger-children 2>/dev/null); do ps -p $p -o command= | grep -q "multiprocessing" && kill $p; done
rm -f rollouts_go; D1=$(( $(date +%s) - T0 )); H1=$(cat $O/attempts.jsonl 2>/dev/null | wc -l)
say "block $N: $((H1 - H0)) attempts in $D1 s, $(( (H1 - H0) * 3600 / D1 )) per hour with loading; $H1 of 100 done"
