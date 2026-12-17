#!/bin/bash
# equilibrium_lp.py regression (coordinator): fixed states, fixed wheels, expected verdicts.
cd "$(dirname "$0")"
O=/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001
pv() { python3 -c "import run; print(run.venv_for('$1')['python'])"; }
P16=$(pv "$(ls /mnt/dockyard/lego-robot-data/outputs/legophys-0.6.16-release/wheels/*.whl)")
P15=$(pv /mnt/dockyard/lego-robot-data/outputs/legophys-0.6.15-release/wheels/legophys-0.6.15-cp312-cp312-manylinux_2_35_aarch64.whl)
fail=0
chk() {  # name python state free expect(regex)
  out=$($2 equilibrium_lp.py $3 $4 2>/dev/null | grep -E "feasible|minimum" | tr '\n' ' ')
  if echo "$out" | grep -qE "$5"; then echo "PASS $1: $out"; else echo "FAIL $1: got '$out' want /$5/"; fail=1; fi; }
chk s1602_cluster_0616 "$P16" $O/coldonly/s1602/states/acc__seed_01602.json 9,27,83,54,52,61,89,91,41,63,77,70 "minimum mu for equilibrium: 0\.5(0[4-9]|1[0-4])"
chk s1647_b71_0615 "$P15" $O/coldonly0615/s1647/states/acc__seed_01647.json 71 "feasible at mu=0\.5: True"
chk s1641_b45_0615 "$P15" $O/coldonly0615/s1641/states/acc__seed_01641.json 45 "minimum mu for equilibrium: 0\.57[3-9]|0\.58[0-3]"
exit $fail
