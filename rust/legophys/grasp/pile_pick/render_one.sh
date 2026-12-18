#!/bin/sh
# usage: render_one.sh NPZ NAME "LABEL"   -> /mnt/dockyard/lego-robot-data/review/dense_pick_NAME.{png,mp4}
set -e
cd "$(dirname "$0")"
. /tmp/venv2/bin/activate
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless
R=${REVIEW_DIR:-/mnt/dockyard/lego-robot-data/review}
rm -rf /tmp/dpo/raw_$2
FOLLOW=1 python pp_render.py "$1" /tmp/dpo/raw_$2 --size 640x480 --cam 0.24,0.0,0.04,0.2,240,-30 | tail -1
LABEL="$3" python pp_apng.py /tmp/dpo/raw_$2 $R/dense_pick_$2.png --speed 2 --mp4 $R/dense_pick_$2.mp4
