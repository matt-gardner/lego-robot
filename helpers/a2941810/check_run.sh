#!/bin/bash
# One look at the run: what it does, how long since the last sign, what is wrong. usage: check_run.sh
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/rl-sft-2"; date -u; now=$(date +%s)
P=$(pgrep -f "^[^ ]*/venv/bin/python .*rl_sft.py "); K=$(pgrep -f "^bash rl_forever.sh"); echo "trainer ${P:-NONE} keeper ${K:-NONE}"; [ -z "$P" ] && echo "ALARM: no trainer"
grep -v render_worker rl-sft-2.log | tail -1 | cut -c1-110; tail -1 rl-forever.log | cut -c1-140
[ -e "$O/played.pt" ] && { a=$(( (now - $(stat -f %m "$O/played.pt")) / 60 )); echo "learning since $a min"; [ $a -gt 11 ] && echo "ALARM: learning takes too long"; }
[ -e "$O/played.pt" ] || { a=$(( (now - $(stat -f %m "$O/state.pt")) / 60 )); echo "playing since $a min"; [ $a -gt 22 ] && echo "ALARM: play takes too long"; }
echo "renderers renewed: $(grep -c render_worker rl-sft-2.log)"; sysctl -n vm.swapusage; vm_stat | grep Swapouts; df -g "$O" | tail -1 | awk '{print $4" GB free"}'; ls rl-HOLD THERMAL-STOP "$O/STOP" 2>/dev/null
"$PY" last_row.py | cut -c1-900; for f in whole2-u6.log; do [ -e $f ] && grep -v watches $f; done
