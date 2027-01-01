#!/bin/bash
# In the gap in which block_mix6.sh waits for the corrections: the last two files of its list, which it then finds done. Waits until its other pictures are through.
cd "$(dirname "$0")"; . ./env.sh
until grep -q "renders the scenes push-2" block-mix6.log && ! pgrep -f "turn_render.py|fresh_render.py" > /dev/null; do [ $(date -u +%H%M) -ge 0938 ] && exit 0; sleep 1; done
for x in "round-turn-turn-4 turning-old 1200" "turns-new-1 turning-new 900"; do set -- $x; [ -e THERMAL-STOP ] && exit 1; [ $(date -u +%H%M) -ge 0939 ] && { say "too late for $2"; break; }
  say "gap: renders $2"; $PY -W ignore turn_render.py $1 part-$2.tmp 6 turning=$3 2>&1 | grep -v -e objc -e jitc -e '^$' | tail -2; [ -e part-$2.tmp ] && [ ! -e $2.pkl ] && mv part-$2.tmp $2.pkl; done; date -u
