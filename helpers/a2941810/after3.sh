# Right after the round, everything done by 20:45 (the Gallery's hard limit): the by-heart test from the end weights, then scores of the end, the average and the average with the two faulty arrays reset. usage: after3.sh
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh; N=entity-sft-corrections-3-image/training
until grep -q "ended with" run4.log; do sleep 1; done; tail -1 run4.log; sleep 2
[ -e "$LEGO_ROOT/outputs/$N/averaged/metadata.json" ] || { say "no average: nothing more is started"; exit 1; }
quiet() { grep --line-buffered -v -e objc -e WARN -e Loading -e Reducing; }
UNTIL=${HEART_UNTIL:-2039} STEPS=200 $PY -W ignore by_heart.py by-heart.jsonl $N/kept/013483 open=open frozen=frozen 2>&1 | quiet
say "by heart done"
$PY -W ignore score3.py scores-3.json average=$N/averaged average_reset=$N/averaged+reset 2>&1 | quiet
say "all done"
