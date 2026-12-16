#!/bin/bash
# usage: grasp_matrix.sh PKGDIR OUTDIR [extra env...]  -- legophys grasp matrix (3001 grip sweep step/ramp, 3003 36 N)
PKG=$1; OUT=$2; mkdir -p $OUT
P=/workspace/lego-physics-reliability/.venv/bin/python
cd /workspace/wt-a-grasp
run() { # name args...
  local n=$1; shift
  LEGOPHYS_SERVO_IMPLICIT=1 PYTHONPATH=$PKG timeout 400 $P rust/legophys/grasp/grasp_stress.py "$@" --out $OUT/$n.json >/dev/null 2>&1
  $P -c "
import json;d=json.load(open('$OUT/$n.json'));print('%-22s lift %7.2f mm slip %8.4f mm loads %s' % ('$n', d['lift_m']*1e3, d['slip_total_m']*1e3, [round(x,2) for x in (d.get('jaw_loads_after_lift') or [])]))"
}
for C in ${CLOSES:-0.015383 0.015361 0.01534 0.015302}; do
  run 3001_c${C}_step --part 3001 --yaw-deg 90 --close $C --lift-s 0 --hold-s 3 --xy 0.2 0.05 &
  run 3001_c${C}_ramp --part 3001 --yaw-deg 90 --close $C --lift-s 2 --hold-s 3 --xy 0.2 0.05 &
done
wait
run 3003_0p18_step --xy 0.18 0.05 --hold-s 3 &
run 3003_0p2_step --xy 0.2 0.05 --hold-s 3 &
run 3003_0p2_ramp --xy 0.2 0.05 --lift-s 2 --hold-s 3 &
wait
