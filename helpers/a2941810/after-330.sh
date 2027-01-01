# After the last 330 steps: probe and turn score (one set of weights at a time), then the attempts until 17:40.
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; cd $W; N=entity-sft-corrections-2-last-330
until grep -q "ended with" run3.log; do sleep 3; done
tail -1 run3.log; [ -e "$D/outputs/$N/training/kept/013363/metadata.json" ] || { echo "no final weights: nothing more is started"; exit 1; }
RUN=$N LOG=run3.log bash probe2.sh 13363 r2s1000
nice -n 5 $PY -W ignore turned_score.py score r1=entity-sft-corrections-1/training/kept/012363 r2s670=entity-sft-corrections-2-same-model/training r2s1000=$N/training/kept/013363 > turned-score.txt 2>&1
grep -v objc turned-score.txt | tail -4
date +"%T measured"
[ "$(date +%H%M)" -lt 1735 ] || exit 0
rm -f rollouts_finish rollouts_off rollouts_over; touch rollouts_go
bash validate.sh sft-eval-1 final > final-attempts.log 2>&1; tail -5 final-attempts.log
