#!/bin/bash
# The 106 once with any saved weights, while nothing else plays or learns. usage: test106.sh KEY WEIGHTS-BELOW-OUTPUTS SERVER EVALUATIONS.jsonl STEP      e.g. test106.sh rl-test-1-u5 rl-test-1/weights-5 sft-eval-28 rl-test-1/evaluations.jsonl 5
# Prints "THE 106: N of 106". Exit 3: the server isn't there; exit 4: not all 106 were played.
cd "$(dirname "$0")"; . ./env.sh; K=$1; M=$2; S=$3; L="$LEGO_ROOT/outputs/$4"; U=$5; A="validation/$K-exact/attempts.jsonl"; unset SEED STARTS NAME AHEAD KEEP EACH HEAD RECORDINGS COLLECT; export SLOTS=24
[ -s "$LEGO_ROOT/outputs/$M/model.pt" ] || { say "no weights $M"; exit 1; }; [ -d "$E/$S" ] && [ ! -e "$E/$S/STOPPED" ] || { say "no server $S"; exit 3; }
gpu_busy && { say "GPU busy"; exit 1; }
for i in $(seq 1 300); do [ -e "$E/$S/ready.npz" ] || [ -e "servers/$S/server.json" ] && break; sleep 1; done
rm -f rollouts_off rollouts_finish rollouts_over; touch rollouts_go; $PY cool.py heat-play.jsonl > /dev/null & H=$!; trap 'kill $H 2>/dev/null' EXIT
say "=== the 106 on $S with $M"; WEIGHTS=$M CODE="$CODES/code-seen" WORKERS=2 MOST=8 LIMIT=14 TOLD='{}' FINISH=1 $PY -W ignore validate.py play "$W/validation/$K-exact" "$E/$S" > "play-$K-exact.log" 2>&1
[ "$(grep -c . "$A" 2>/dev/null)" = 106 ] || { say "ONLY $(grep -c . "$A" 2>/dev/null) OF THE 106 PLAYED: $(grep -v -e jitc -e objc "play-$K-exact.log" | tail -2 | cut -c1-200)"; exit 4; }
say "THE 106: $(jq -s '[.[]|select(.success)]|length' "$A") of 106"
$PY - "$A" "$U" "$L" <<'P'
import json, sys
from collections import defaultdict
rows, by = [json.loads(line) for line in open(sys.argv[1])], defaultdict(lambda: [0, 0])
for r in rows:
    by[r['kind']][0] += bool(r['success']); by[r['kind']][1] += 1
print({k: f'{a}/{n}' for k, (a, n) in by.items()})
with open(sys.argv[3], 'a') as f:
    f.write(json.dumps(dict(update=int(sys.argv[2]), counts={k: dict(successes=a, episodes=n) for k, (a, n) in by.items()}, sft_error=None)) + '\n')
P
$PY -W ignore validate.py compare "validation/$K-exact" validation/night-1-s1500-exact 2>/dev/null; $PY -W ignore stuck.py "$K-exact" 2>/dev/null
