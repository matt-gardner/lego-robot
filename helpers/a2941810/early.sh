# After the error rounds: the new run's average at step 150 on the 106, told exactly, then with errors. Is a shorter run any better? No round starts after 01:47Z. usage: early.sh
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; S="$E/sft-eval-5"; LAST=$(date -j -u -f "%Y-%m-%d %H:%M" "2026-12-27 01:47" +%s)
$PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
export WEIGHTS=seen-box-from-g/training/kept/013633/averaged CODE="$CODES/code-seen" SLOTS=24 WORKERS=1 MOST=8 LIMIT=11
for how in exact; do  # Without errors only: Matt, Dec 27, 01:21Z.
  [ -e THERMAL-STOP ] && { say "stopped by heat"; break; }
  gpu_busy && { say "GPU busy"; break; }
  [ $(date +%s) -ge $LAST ] && { say "no time for $how"; break; }
  [ $how = errors ] && export TOLD="$(cat seen-errors.json)" || export TOLD='{}'
  say "=== step 150 told $how"; nice -n 5 $PY -W ignore validate.py play "$W/validation/seenbox150-$how" "$S" 2>&1 | grep --line-buffered -E "106 of|error:|Error|refused"
  for other in converted seenbox; do echo "step 150 against $other"; $PY -W ignore validate.py compare validation/seenbox150-$how validation/$other-$how 2>/dev/null | grep -E "  all|whole"; done
done
say "EARLY PLAYED"; gpu_busy; date -u
