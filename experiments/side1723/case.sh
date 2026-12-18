#!/usr/bin/env bash
set -eu
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); P=$ROOT/rust/legophys/grasp/pile_pick
D=/mnt/dockyard/lego-robot-data; O=$D/outputs/side1723/s${1}t${2}; mkdir -p "$O"
export ROBOT_FILE=$D/outputs/dense-pick/scan/robot-6d84c235.json LEGOPHYS_PROFILE=exact OPENBLAS_NUM_THREADS=1 ARM_DT=0.002 OPEN_FRAC=0.3 JAW_BAND_RULE=swept LOCAL_WIDTH=1 PLANE_TOL_DEG=90
export PILE=$D/lego-canonical/piles-rust-v13-0616-list26/batch_1710-1749/seed_0$1/pile_0001 TARGET=$2
PY=${PY:-/tmp/sideenv/bin/python}; cd "$P"
case $3 in
plan) "$PY" base_search.py "$O/plan.json";;
grasp|place) ONLY=0; if [[ $3 == grasp ]]; then ONLY=1; fi; "$PY" -u bs_run.py "$O/plan.json" "$O/$3.npz" GRASP_ONLY=$ONLY;;
esac
