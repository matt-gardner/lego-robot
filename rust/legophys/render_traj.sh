#!/bin/bash
# Render a pile trajectory .npz to an animated WebP (engines side by side), CPU-only.
# MuJoCo offscreen via the container's Mesa EGL (surfaceless llvmpipe); PIL (system python3) assembles.
# usage: render_traj.sh TRAJ.npz OUT_BASENAME [traj_frames.py args: --focus --body I --size WxH]
# env: SPEEDS="1 4" (playback speeds to assemble; default "1"), GIF=1 to also write GIFs.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
T=$1; O=$2; shift 2
/workspace/lego-physics-reliability/.venv/bin/python $H/traj_frames.py "$T" "$O.frames.npz" "$@"
FPS=$(/workspace/lego-physics-reliability/.venv/bin/python -c "import numpy as np,json,sys; d=np.load(sys.argv[1]); print(json.loads(str(d['settings_json'])).get('fps',30) if 'settings_json' in d.files else 30)" "$T")
for S in ${SPEEDS:-1}; do
  SUF=""; [ "$S" != 1 ] && SUF="_${S}x"
  G="--no-gif"; [ "${GIF:-0}" = 1 ] && G=""
  /usr/bin/python3 $H/traj_video.py "$O.frames.raw" "$O$SUF" --fps $FPS --speed $S $G
done
rm -rf "$O.frames.raw"
