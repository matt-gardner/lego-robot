# Fresh attempts block after block, about two hours (Matt, Dec 25, 17:25: "start data collection now ... about 2 hours of data collection, then SFT"). usage: collect.sh FIRST LAST UNTIL(HHMM)
# While the file collect_hold exists nothing new is begun and the running block stops; without it the block goes on where it was.
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W
while pgrep -f "bash dagger.sh" > /dev/null; do sleep 2; done
for N in $(seq $1 $2); do
  while :; do
    [ "$(date +%H%M)" -ge $3 ] && { echo "$(date +%T) time is over"; exit 0; }
    [ -e rollouts_off ] && { echo "$(date +%T) stopped by rollouts_off"; exit 1; }
    [ -e rollouts_over ] && { echo "$(date +%T) gave the memory back by its own limit: $(cat rollouts_over)"; exit 1; }
    [ -e collect_hold ] && { sleep 5; continue; }
    LEFT=$(( ($(date -j -f "%H%M%S" ${3}00 +%s) - $(date +%s)) / 60 )); [ $LEFT -lt 2 ] && { echo "$(date +%T) time is over"; exit 0; }
    ( while sleep 2; do [ -e collect_hold ] && { touch rollouts_finish; break; }; done ) & H=$!
    bash dagger.sh $N $LEFT >> dagger-$N.log 2>&1; R=$?; kill $H 2>/dev/null; tail -1 dagger-$N.log
    [ $R = 3 ] && { sleep 10; continue; }  # Something else plays or trains: the block is not given up for that.
    [ -e collect_hold ] && continue
    [ $(cat rollouts-d$N/attempts.jsonl 2>/dev/null | wc -l) -lt 80 ] && [ "$(date +%H%M)" -lt $3 ] && [ ! -e rollouts_off ] && [ ! -e rollouts_over ] && { TRIES=$((${TRIES:-0} + 1)); [ $TRIES -lt 4 ] && { sleep 10; continue; }; }
    TRIES=0
    break
  done
done
echo "$(date +%T) all blocks ended"
