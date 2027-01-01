# Starts the first RL run once the second check has passed in full; otherwise says why not. Log: rl.log
set -u
. /Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work/env.sh
cd /Users/matt/lego-robot-episodes
until grep -q "rl-check-resume-3 done" $W/next.log && grep -q " checked$" $W/next.log; do sleep 2; done
$PY - <<'E' || { say "check not passed; RL not started"; exit 1; }
import json, sys
W = '/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work/'
R = [json.loads(l) for l in open(W + 'rl-check-logs/log.jsonl')]; starts = [r for r in R if 'started' in r]; ends = [r for r in R if 'ended' in r]; U = {r['update']: r for r in R if 'collect_s' in r}
tests = dict(two_kept=U[1]['applied'] and U[2]['applied'], same_state=len(starts) == 2 and starts[1]['first'] == 2 and starts[1]['fingerprint'] == ends[0]['fingerprint'], third_undone=3 in U and U[3]['undone'] and U[3]['restored'],
             memory=all(u['memory_gb'] < 40 and u['memory_errors'] == 0 for u in U.values()), no_episode_errors=sum(u['errors'] for u in U.values()) == 0, ended_well=[e['why'] for e in ends] == ['all updates done'] * 2)
print(tests, ends[0]['fingerprint'], starts[1]['fingerprint'], flush=True); sys.exit(0 if all(tests.values()) else 1)
E
pgrep -f "^[^ ]*python[^ ]* .*(so101.train_entity_sim|train_rl.py|compare_weights.py)" >/dev/null && { say "the GPU is in use"; exit 1; }
O=$D/outputs/grasp-rl-1
$PY $W/prepare_rl.py grasp-rl-1 k rl-3-train rl-3-eval --decisions 6 || exit 1
say "RL starts, code $(git log --oneline -1)"
$PY scripts/sync_gpu_dashboard.py --local --job-id grasp-rl-1 --output $O --launch-command $O/prepared.json > $W/grasp-rl-1.log 2>&1; say "RL ended, status $?"
