cd /tmp/planner; E=/mnt/data/lego-planner-takeover; date -u +%T; ls $E/loop/STOP 2>/dev/null
for r in "$@"; do echo $r; python3 round.py $r 2>/dev/null | head -2; done
grep "again with" loop-worker.log | tail -1;  grep '"waiting"' $E/work/loop-worker/status.json; tail -n 1 loop-worker.log | cut -c1-60
tail -n 900 memory.log | awk '{if($3>m)m=$3}END{print "max MB",m}'; find $E/work/matt-queue -mmin -60 -type f | head -4
ps -eo args | grep "[s]tand_mass.py" | grep -v timeout | grep -o "seed-[0-9]* --not" | paste -sd' '
tail -n 1 LOAD-LIMIT.txt | cut -c1-120
