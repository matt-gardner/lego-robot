#!/bin/bash
# Block 18:50Z: 8 noises on the 157 states (~2 min), then the tests. usage: tests_then_noise.sh LAST(HH:MM UTC)
cd "$(dirname "$0")"; . ./env.sh; gpu_busy && { say "GPU busy"; exit 1; }; $PY cool.py heat-noise.jsonl & H=$!
$PY -W ignore many_noise.py mix2=turn-mix-2/training/averaged 2>&1 | grep -v -e objc -e "^{" | tail -15; $PY -W ignore many_noise.py winner=clean-corrections/training/averaged 2>&1 | grep "^winner"; $PY join_noise.py; kill $H; say "NOISE DONE"
bash mix_tests.sh turnmix2 turn-mix-2/training/averaged "$1"
