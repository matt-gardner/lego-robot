#!/bin/bash
# One look at everything of grpo-2 and the jobs beside it. usage: watch.sh [FROM-UPDATE]
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/grpo-2"; E="$LEGO_ROOT/data/collection-logs/episode-tests"; date -u; echo "loop $(pgrep -f '^bash rl_loop.sh' | xargs)"
echo "last try $(ls -laT "$E/rl-24-rc6"/episodes-*.jsonl | awk '{print $8}' | sort | tail -1) (Pacific), plays $(jq -c '[.update,.at]' "$O/now.json")"; $PY grpo2_show.py ${1:-32}; tail -1 "$O/log.jsonl" | jq -c '.direction'
grep "STANDS STILL\|HUNG\|give way\|WARNING, \|MOVED\|RUN ENDS\|Error:" grpo-2.log | tail -2 | cut -c1-160; tail -2 grpo2-run.log; vm_stat | grep Swapouts; for f in nft-big.log real25.log keep-played.log halves.log; do echo "== $f"; tail -4 $f | cut -c1-260; done
