#!/bin/bash
# The 106 with the running mean of a lessons run once step N is saved; the lessons go on meanwhile. usage: lessons_test.sh NAME STEP SERVER
cd "$(dirname "$0")"; . ./env.sh; N=$1; U=$2; S=$3; O="$LEGO_ROOT/outputs/$N"; M=$N/weights-$U-mean; K=$N-s$U; export SLOTS=24
until grep -q "^{\"step\": $U," "$O/log.jsonl" 2>/dev/null; do tail -3 "$N.log" | grep -q "LESSONS RUN OVER" && { say "the lessons ended before step $U"; exit 1; }; sleep 2; done
[ -s "$LEGO_ROOT/outputs/$M/model.pt" ] || { say "no weights $M"; exit 1; }
for i in $(seq 1 300); do [ -e "$E/$S/ready.npz" ] || [ -e "servers/$S/server.json" ] && break; sleep 1; done
rm -f rollouts_off rollouts_finish rollouts_over; touch rollouts_go; date -v+15M "+%-I:%M %p" | tr A-Z a-z > PLAY-OFF; trap 'rm -f PLAY-OFF' EXIT  # The lessons run watches the heat already.
say "=== the 106 on $S with $M"; WEIGHTS=$M CODE="$CODES/$(grep -q told_distance "$LEGO_ROOT/outputs/$M/entity_config.json" && echo code-closing || echo code-seen)" WORKERS=2 MOST=8 LIMIT=14 TOLD='{}' FINISH=1 $PY -W ignore validate.py play "$W/validation/$K-exact" "$E/$S" > "play-$K-exact.log" 2>&1
A="validation/$K-exact/attempts.jsonl"; say "THE 106: $(jq -s '[.[]|select(.success)]|length' "$A") of $(grep -c . "$A")"
$PY - "$A" "$U" "$O/evaluations.jsonl" <<'P'
import json, sys
from collections import defaultdict
rows = [json.loads(line) for line in open(sys.argv[1])]
by = defaultdict(lambda: [0, 0])
for r in rows:
    by[r['kind']][0] += bool(r['success']); by[r['kind']][1] += 1
print({k: f'{a}/{n}' for k, (a, n) in by.items()})
if len(rows) == 106:
    with open(sys.argv[3], 'a') as f:
        f.write(json.dumps(dict(step=int(sys.argv[2]), counts={k: dict(successes=a, episodes=n) for k, (a, n) in by.items()}, sft_error=None)) + '\n')
    print('written')
P
for o in turnmix7-exact rl2-u10-exact; do $PY -W ignore validate.py compare validation/$K-exact validation/$o 2>/dev/null; done
$PY -W ignore whole_ways2.py turnmix7-exact rl2-u10-exact $K-exact 2>/dev/null
say "TEST DONE"
