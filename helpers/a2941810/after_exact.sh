# Behind the no-errors run: its average on the 106 told exactly, if there is time; everything off the GPU by 02:58Z (the Gallery has it from 03:00Z). usage: after_exact.sh
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; S="$E/sft-eval-5"; N=seen-exact-data-of-g; T="$LEGO_ROOT/outputs/$N/training"
at() { date -j -u -f "%Y-%m-%d %H:%M" "2026-12-27 $1" +%s; }
while ! grep -q " ended$" run-exact.log; do [ $(date +%s) -ge $(at 02:54) ] && [ ! -e "$T/STOP" ] && { say "OUT OF TIME: the run saves and stops"; echo "out of time" > "$T/STOP"; }; sleep 3; done; sleep 9
$PY run_state.py $N | grep -v "^  "
if [ -e THERMAL-STOP ]; then say "stopped by heat"
elif [ ! -e "$T/averaged/model.pt" ]; then say "NO AVERAGE"
elif gpu_busy; then say "GPU busy"
elif [ $(date +%s) -ge $(at 02:51) ]; then say "no time for the 106"
else
  rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!
  export WEIGHTS=$N/training/averaged CODE="$CODES/code-seen" SLOTS=24 WORKERS=1 MOST=8 LIMIT=11 TOLD='{}'
  say "=== $N told exact"; nice -n 5 $PY -W ignore validate.py play "$W/validation/exactg-exact" "$S" > play-exact.log 2>&1 & V=$!
  while kill -0 $V 2>/dev/null; do [ $(date +%s) -ge $(at 02:58) ] && { say "OUT OF TIME: the play stops"; kill $V; sleep 5; }; sleep 2; done; kill $H
  grep -E "106 of|error:|Error|refused" play-exact.log
  for other in converted-exact seenbox-exact G-old r2-old; do echo "against $other"; $PY -W ignore validate.py compare validation/exactg-exact validation/$other 2>/dev/null | grep -E "  "; done
fi
say "ALL OFF"; gpu_busy; date -u
