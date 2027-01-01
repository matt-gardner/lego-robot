#!/bin/bash
# Block part 1, GPU ONLY FOR US (the renderer draws through Metal): new turn scenes, then windows until UNTIL, then the picture part's answers. usage: mix_render.sh UNTIL(HHMM UTC) SET:OUT.pkl ...
cd "$(dirname "$0")"; . ./env.sh; UNTIL=$1; shift; now() { echo $((10#$(date -u +%H%M))); }
gpu_busy && { say "GPU busy"; exit 1; }; rm -f mix_stop mix-windows/STOP THERMAL-NOTE
$PY cool.py heat-mix-render.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT; say "RENDERING BEGINS"
for one in "$@"; do $PY -W ignore turn_render.py "${one%%:*}" "${one#*:}" 6 2>&1 | grep -v -e objc -e jitc | tail -3; done
RENDERERS=${R:-4} RENDERERS_CORRECTIONS=${RC:-3} $PY -W ignore dump_light.py mix-dump mix-windows 900 > dump-mix.log 2>&1 & J=$!
while kill -0 $J 2>/dev/null; do sleep 2; { [ "$(now)" -ge $((10#$UNTIL)) ] || [ -e THERMAL-STOP ] || [ -e mix_stop ]; } && touch mix-windows/STOP; done
grep "a window" dump-mix.log | tail -1; ls mix-windows | grep -c '^[0-9].*pt$'
[ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }
say "picture answers"; $PY -W ignore fast_mix.py features mix-windows mps 2>&1 | grep -v -e objc -e jitc | tail -3; say "RENDERING DONE"
