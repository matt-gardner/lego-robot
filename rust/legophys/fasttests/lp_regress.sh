#!/bin/bash
# equilibrium_lp.py regression (coordinator): fixed states, expected verdicts.
# Capture rule (after B's overhold finding): rows from LEGOPHYS_PROFILE=exact (stick616e) at LP_ROW_TICK=4, probe 50 um,
# legophys.CONFIG must be logged. Default-engine tick-4 rows are NOT canonical (F4 moves movers in ticks 1-3).
# Verdicts use the bracket rule (equilibrium_lp.py default LP_PYRAMID=bracket): FEASIBLE / MARGINAL / INFEASIBLE.
cd "$(dirname "$0")"
O=/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001
pv() { python3 -c "import run; print(run.venv_for('$1')['python'])"; }
PE=$(pv "$(ls /mnt/dockyard/lego-robot-data/outputs/physics-pile-defects-b/diag-wheels/stick616e/*.whl)")
fail=0
chk() {  # name state free expect(regex)
  out=$(LEGOPHYS_PROFILE=exact LP_ROW_TICK=4 LP_PROBE_UM=50 $PE equilibrium_lp.py $2 $3 2>&1 | grep -E "LEGOPHYS_CONFIG|pyramid|VERDICT" | tr '\n' ' ')
  echo "$out" | grep -q "profile=exact" || { echo "FAIL $1: legophys.CONFIG not logged / profile not exact"; fail=1; return; }
  echo "$out" | grep -q "pyramid bracket" || { echo "FAIL $1: LP not in bracket mode"; fail=1; return; }
  if echo "$out" | grep -qE "$4"; then echo "PASS $1: $(echo "$out" | grep -oE 'VERDICT.*')"; else echo "FAIL $1: got '$out' want /$4/"; fail=1; fi; }
chk s1602_cluster $O/coldonly/s1602/states/acc__seed_01602.json 9,27,83,54,52,61,89,91,41,63,77,70 "VERDICT FEASIBLE"
chk s1622_overhold $O/coldonly/s1622/states/acc__seed_01622.json 119,135 "VERDICT FEASIBLE"
chk s1643_overhold $O/coldonly0615/s1643/states/acc__seed_01643.json 138 "VERDICT FEASIBLE"
chk s1647_b71 $O/coldonly0615/s1647/states/acc__seed_01647.json 71 "VERDICT FEASIBLE"
chk s1641_b45 $O/coldonly0615/s1641/states/acc__seed_01641.json 45 "VERDICT INFEASIBLE \(circumscribed min mu 0\.5[4-6]"
chk s1615_b145 $O/coldonly/s1615/states/acc__seed_01615.json 145 "VERDICT FEASIBLE"
exit $fail
