# Which of the simulated errors costs what: the 106 with converted G, each group alone; same starts, noise and errors as in the round with all of them. A diagnosis, no verdict. usage: parts.sh
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; S="$E/sft-eval-5"; LAST=$(date -j -u -f "%Y-%m-%d %H:%M" "2026-12-27 01:47" +%s)
until grep -qE "GPU FREE|busy|no time|stopped" after-plays.log; do sleep 3; done; sleep 3
rm -f rollouts_off rollouts_finish; touch rollouts_go
$PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
export WEIGHTS=seen-check-a2941810/training/best CODE="$CODES/code-seen" SLOTS=24 WORKERS=1 MOST=8 LIMIT=11
play() {
  [ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }
  gpu_busy && { say "GPU busy"; exit 1; }
  [ $(date +%s) -ge $LAST ] && { say "no time for $1"; return; }
  export TOLD="$2"; say "=== only $1 $2"
  nice -n 5 $PY -W ignore validate.py play "$W/validation/converted-only-$1" "$S" 2>&1 | grep --line-buffered -E "106 of|error:|Error|refused"
  for other in exact errors; do echo "$1 against $other"; $PY -W ignore validate.py compare validation/converted-only-$1 validation/converted-$other 2>/dev/null | grep -E "  all|whole"; done
}
play place '{"place_mm": 8}'
play stale '{"hidden_mm": 60, "loss_s": 0.5}'
play box '{"edge_px": 1, "edge_share": 0.04, "least_px": 30, "gone": 0.05, "gone_s": 0.5, "neighbour": 0.02, "neighbour_s": 0.5, "delay": 1}'
play camera '{"turn_deg": 1, "jitter_deg": 0.3}'
say "PARTS PLAYED"; gpu_busy
