#!/bin/bash
# In the first minutes of the block: a few real steps of the fast trainer on the GPU, beside the rendering: weight update, average, saving, seconds a step.
cd "$(dirname "$0")"; . ./env.sh; rm -rf "$LEGO_ROOT/outputs/mix-try"; rm -f mix-try.jsonl
STEPS=${1:-60} EVERY=1000 FILES=1 GB=40 PYTHONUNBUFFERED=1 $PY -W ignore fast_mix.py train mix-dry mix-try 2>&1 | grep -v -e objc -e jitc | tail -12 | cut -c1-900
$PY -W ignore drift.py try=mix-try/training/averaged 2>&1 | tail -1 | cut -c1-400; say "TRY DONE"
