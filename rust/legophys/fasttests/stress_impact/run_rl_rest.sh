#!/bin/bash
# RL-rest v3: first 50 of the seed-20260116 shuffle (rl-rest/sample50.txt), {0.6.12, 0.6.13 zero-plus 7e54e99} x
# {warm, cold}, 30 s, per-tick and 30 fps path windows, 3 workers, resumable. Piles interleaved so partial
# results are balanced across the 4 combos.
cd /mnt/dockyard/lego-robot-data/outputs/physics-stress-impact
while read p; do for b in 0612a 0613; do for m in warm cold; do echo "$p $b $m"; done; done; done < rl-rest/sample50.txt > rl-rest/jobs50.txt
cat rl-rest/jobs50.txt | xargs -P ${P:-3} -L1 bash -c '
o=rl-rest/$1-$2.jsonl; grep -q "\"${0#*lego-canonical/}\", \"mode\": \"$2\"" $o 2>/dev/null && exit 0
nice -n 10 /workspace/lego-venv-$1/bin/python rl_rest.py $0 $2 $o > /dev/null 2>> rl-rest/errors.log || echo "fail $0 $1 $2" >> rl-rest/errors.log'
echo finished
