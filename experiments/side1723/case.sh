#!/usr/bin/env bash
set -eu
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); P=$ROOT/rust/legophys/grasp/pile_pick
D=/mnt/dockyard/lego-robot-data; O=$D/outputs/side1723/s${1}t${2}; mkdir -p "$O"
export ROBOT_FILE=$D/outputs/dense-pick/scan/robot-6d84c235.json LEGOPHYS_PROFILE=exact LEGOPHYS_STICK_R1=1 OPENBLAS_NUM_THREADS=1 ARM_DT=0.002 OPEN_FRAC=0.3 JAW_BAND_RULE=swept LOCAL_WIDTH=1 PLANE_TOL_DEG=90
export PILE=$D/lego-canonical/piles-rust-v13-0616-list26/batch_1710-1749/seed_0$1/pile_0001 TARGET=$2
PY=${PY:-/tmp/sideenv/bin/python}; cd "$P"
"$PY" -c 'import legophys,hashlib;assert "profile=exact" in legophys.CONFIG and "STICK_R1=1" in legophys.CONFIG and hashlib.file_digest(open(legophys._native.__file__,"rb"),"sha256").hexdigest()=="ca0b69a5dedae1eed54a321e10eb8c156321d976acf3bacc461544941538e042"'
case $3 in
plan) "$PY" base_search.py "$O/plan.json";;
grasp|place) ONLY=0; if [[ $3 == grasp ]]; then ONLY=1; fi; "$PY" -u bs_run.py "$O/plan.json" "$O/${4:-$3}.npz" GRASP_ONLY=$ONLY;;
esac
