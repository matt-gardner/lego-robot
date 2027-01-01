# After turn_away.py and the rendering of the turned scenes: what can be read where, and do places follow their goal? One set of weights at a time.
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh
C=/Users/matt/data/dockyard/lego-planner-takeover/corrections; S670=entity-sft-corrections-2-same-model/training; A=entity-sft-corrections-3-image/training/averaged
quiet() { grep --line-buffered -v -e objc -e WARN -e Reducing -e Loading -e jitc; }
plans() { nice -n 5 $PY -W ignore -c "import sys; sys.argv = sys.argv[1:]; f = sys.argv[0]; exec(compile(open(f).read(), f, 'exec'), {'__name__': '__main__', '__file__': f})" $W/plans_for.py "$@" 2>&1 | quiet; }
while pgrep -f "^[^ ]*python[^ ]* .*turn_away.py" > /dev/null; do sleep 2; done
say "goal"; nice -n 5 $PY -W ignore read_goal.py s670=$S670 2>&1 | quiet
while pgrep -f "^[^ ]*python[^ ]* .*plans_for.py" > /dev/null; do sleep 2; done
say "place pairs"; plans $C/EVALUATION-ONLY-place-close-goals $S670 $W/panels/place-goals-670.npz
say "lie"; nice -n 5 $PY -W ignore read_lie.py features s670=$S670 r3=$A 2>&1 | quiet
nice -n 5 $PY -W ignore read_lie.py read box-only s670-before s670-after s670-read r3-after r3-read 2>&1 | quiet; say "all done"
