#!/usr/bin/env bash
set -eu
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); D=/mnt/dockyard/lego-robot-data; O=$D/outputs/side1723/s1723t23; name=$2
export PILE=$D/lego-canonical/piles-rust-v13-0616-list26/batch_1710-1749/seed_01723/pile_0001 TARGET=23 ROBOT_FILE=$D/outputs/dense-pick/scan/robot-6d84c235.json OPEN_FRAC=${3:-.3} JAW_BAND_RULE=swept LEGOPHYS_PROFILE=exact LEGOPHYS_STICK_R1=1 ARM_DT=.002 OPENBLAS_NUM_THREADS=1
py=${PY:-/tmp/sideenv/bin/python}; cd "$ROOT/rust/legophys/grasp/pile_pick"; "$py" -c 'import legophys; assert "profile=exact" in legophys.CONFIG and "STICK_R1=1" in legophys.CONFIG'; test ! -f "$O/$name.npz"; cp --no-clobber "$1" "$O/$name.plan.json"; "$py" -u bs_run.py "$O/$name.plan.json" "$O/$name.npz" GRASP_ONLY=1 GOAL=0.20,-0.16; "$py" "$ROOT/experiments/side1723/outcome.py" "$O/$name.npz"; "$py" "$ROOT/experiments/side1723/movie.py" "$O/$name.npz"
