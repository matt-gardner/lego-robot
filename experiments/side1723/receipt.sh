#!/usr/bin/env bash
set -eu
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); P=$ROOT/rust/legophys/grasp/pile_pick; run=$1; py=${PY:-/tmp/sideenv/bin/python}; export OPENBLAS_NUM_THREADS=1
for ((i=0;i<240;i++)); do if test -s "$run" && unzip -tqq "$run"; then break; fi; sleep 4; done
test -s "$run"; "$py" -c 'import json,sys,numpy as np;r=json.loads(str(np.load(sys.argv[1])["result"])); print("outcome",r.get("picked"),r.get("placed"),r.get("grasp_pass"));sys.exit(0 if r.get("picked") else 2)' "$run"
case $2 in
replay) exec "$py" "$ROOT/experiments/side1723/replay.py" "$run";;
energy) exec "$py" "$P/dense_verify.py" "$run" "${run%.npz}.energy.json";;
esac
