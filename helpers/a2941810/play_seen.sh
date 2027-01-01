# The 106 for a model with the seen command: told with the training errors, then without. Same starts and noise as G's. usage: play_seen.sh SHORTNAME WEIGHTS-BELOW-OUTPUTS [errors|exact ...]
# Waits for nothing: start it only when no other GPU program runs.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; N=$1 WEIGHTS=$2; shift 2; S="$E/sft-eval-5"
[ ! -e "$S/STOPPED" ] || { say "the server has ended"; exit 1; }
gpu_busy && { say "another GPU program runs"; exit 1; }
[ -e THERMAL-STOP ] && { say "stopped by heat: $(cat THERMAL-STOP)"; exit 1; }
rm -f rollouts_off rollouts_finish; touch rollouts_go
$PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
export WEIGHTS CODE="$CODES/code-seen" SLOTS=24 WORKERS=1 MOST=8 LIMIT=11
quiet() { grep --line-buffered -v -E "objc|arning|WARN|Reducing|Loading|jitc|^  [a-z].*@"; }
for how in ${@:-errors exact}; do
  [ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }
  [ $how = errors ] && export TOLD="$(cat seen-errors.json)" || export TOLD='{}'
  say "=== $N told $how"; nice -n 5 $PY -W ignore validate.py play "$W/validation/$N-$how" "$S" 2>&1 | quiet | grep -v -E "against|before .* now"
  for other in G-old r2-old; do $PY -W ignore validate.py compare "$W/validation/$N-$how" "$W/validation/$other" 2>/dev/null; done
done
[ -e "validation/$N-errors" ] && [ -e "validation/$N-exact" ] && $PY -W ignore validate.py compare "$W/validation/$N-errors" "$W/validation/$N-exact" 2>/dev/null
say "PLAYED $N"
