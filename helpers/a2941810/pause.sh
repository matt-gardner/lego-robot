# After the validation at an update: ends grasp-rl-1 at that boundary, then waits in hold.sh. usage: pause.sh UPDATE COMMIT NEW_ROOT OLD_SERVERS_PREFIX LAUNCHER_FOLDER. The word goes into $W/goUPDATE, see hold.sh.
set -u
. /Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work/env.sh
u=$1 commit=$2 new=$3 pre=$4 K=$5; O=$D/outputs/grasp-rl-1; R=/Users/matt/lego-robot-episodes; rm -f $W/go$u $W/switch_begun
trainers() { pgrep -f "^[^ ]*python[^ ]* .*train_rl.py"; }
until grep -q "\"update\": $u," $O/training/log.jsonl; do trainers > /dev/null || { sleep 60; trainers > /dev/null || { say "PROBLEM: the trainer is gone before update $u"; exit 1; }; }; sleep 2; done
say "update $u done, validation runs; asks the trainer to stop after it"; touch $O/training/STOP
while trainers > /dev/null; do sleep 1; done
while pgrep -f "sync_gpu_dashboard.py .*grasp-rl-1" > /dev/null; do sleep 1; done
tail -1 $O/training/log.jsonl; tail -1 $O/training/log.jsonl | grep -q "\"why\": \"stopped\", \"update\": $u," || { say "PROBLEM: the run did not end as asked; nothing resumed"; exit 1; }
$PY $W/rl_report.py $O/training | tail -9
mkdir $O/$K && mv $O/local_process.json $O/trainer.log $O/prepared.json $O/$K/ && cp -p $O/training/log.jsonl $O/$K/log-before.jsonl && rm $O/training/STOP || { say "PROBLEM: could not set the old files aside"; exit 1; }
$PY - $O/training/evaluations.jsonl $u <<'E'; worse=$?
import json, sys
e = [json.loads(l) for l in open(sys.argv[1])][-1]
a, b, c = (sum(v[k] for v in e['counts'].values()) for k in ('successes', 'episodes', 'errors')); print(f"validation after {e['update']}: {a}/{b}, {c} errors (start 45/106)"); sys.exit(0 if e['update'] == int(sys.argv[2]) and a >= 37 and b >= 100 else 1)
E
git -C $R merge -q --ff-only $commit || { say "PROBLEM: checkout not updated"; exit 1; }
say "checkout: $(git -C $R log --oneline -1)"
export MANIFEST=$W/manifest$u.json; rm -f $MANIFEST; $PY $W/check_root.py "$D" || say "PROBLEM: the old place itself is not complete"
say "STOPPED AND SAVED, everything in $O is complete; $([ $worse = 0 ] && echo "waits for the word, or 45 minutes unless the switch begins" || echo "validation clearly worse or incomplete: waits for the word without limit")"
exec bash $W/hold.sh "$D" "$new" $pre $worse 2700 go$u
