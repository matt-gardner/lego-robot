#!/bin/bash
# The new turned scenes as rows for the pool (GPU, two renderers, beside the training). Finished files are left as they are. usage: render_turns.sh SET...      e.g. turns-round12 turns-round13
cd "$(dirname "$0")"; . ./env.sh
job() { [ -e "$2" ] && return; [ -e THERMAL-STOP ] && { say "THERMAL-STOP"; exit 1; }; say "renders $2"; "$PY" -W ignore turn_render.py "$1" "part-$2.tmp" 2 $3 2>&1 | grep -v -e objc -e jitc -e '^$' | tail -2 | cut -c1-300; [ -s "part-$2.tmp" ] && mv "part-$2.tmp" "$2" || { say "FAILED $2"; exit 1; }; }
for s in "$@"; do job "$s" "$s.pkl" ""; job "$s" "turning-$s.pkl" turning; job "$s" "early-$s.pkl" early; done
say "RENDERED $*"
