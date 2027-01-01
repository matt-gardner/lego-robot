#!/bin/bash
# The probe "learnt? carried over?" (coordinator, 03:47Z): ~5 min GPU, in the correctors' gap of R4. usage: probe_carry.sh
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh
gpu_busy && { say "GPU busy"; exit 1; }; [ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }
[ -n "${MORE:-}" ] && $PY -W ignore carry_over.py prepare  # MORE="dagger-4/before-lift ...": R4's new corrections as unseen ones.
$PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT; say "PROBE BEGINS"
$PY -W ignore carry_over.py plans winner=clean-corrections/training/averaged R3=dagger-3/training/averaged R2=dagger-2/training/averaged steps-150=steps-only/training/kept/014533/averaged 2>/dev/null
say "GPU free"; $PY -W ignore carry_over.py report R2 R3 steps-150 | tee carry-over.txt; say "PROBE DONE"
