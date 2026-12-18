#!/bin/sh
# usage: render_push.sh NPZ NAME "LABEL" OUTDIR   -> OUTDIR/NAME.{png,mp4}  (dense-pick's render_one.sh settings)
set -e
cd "$(dirname "$0")"
PY=${RENDER_PY:-/workspace/venv-0616/bin/python}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless
RAW=/workspace/push-raw/raw_$2
rm -rf $RAW; mkdir -p /workspace/push-raw
FOLLOW=1 $PY pp_render.py "$1" $RAW --size 640x480 --cam 0.24,0.0,0.04,0.2,240,-30 | tail -1
LABEL="$3" $PY pp_apng.py $RAW $4/$2.png --speed 2 --mp4 $4/$2.mp4
