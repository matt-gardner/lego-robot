# Waits until COUNT attempts are finished (or the player is gone), then copies the new ones to attempts-3: files first, the list last. usage: deliver.sh COUNT
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; F=$W/rollouts-2; O=/Users/matt/data/dockyard/lego-planner-takeover/attempts-3; mkdir -p $O/decisions $O/motion
n() { [ -e $F/attempts.jsonl ] && wc -l < $F/attempts.jsonl | tr -d ' ' || echo 0; }
while [ $(n) -lt $1 ] && pgrep -f "rollouts.py play" > /dev/null; do sleep 10; done
c=$(n); head -$c $F/attempts.jsonl > $O/.attempts.part
for a in $(python3 -c "import json,sys;[print(json.loads(l)['attempt']) for l in open('$O/.attempts.part')]"); do for k in decisions motion; do [ -e $O/$k/$a.npz ] || { cp $F/$k/$a.npz $O/$k/.$a.part && mv $O/$k/.$a.part $O/$k/$a.npz; }; done; done
cp $F/starts.json $O/; mv $O/.attempts.part $O/attempts.jsonl; chmod -R a+rX $O; date
python3 - $O $1 <<'P'
import json,sys
r=[json.loads(l) for l in open(sys.argv[1]+'/attempts.jsonl')]; print(len(r),'attempts, piles',len({x['trajectory'].split('/')[0] for x in r}),'files',len(list(__import__('pathlib').Path(sys.argv[1]).glob('decisions/*.npz'))))
for c in ('grasp','view','place','push'): print(c,{k:f"{sum(x['success'] for x in p)}/{len(p)}" for k in ('whole','late','late beside') if (p:=[x for x in r if x['command']==c and x['kind']==k])})
P
grep -v "objc\|jitc\|refused\|no start" $W/rollouts-2.log | tail -4; memory_pressure -Q | tail -1; sysctl -n vm.swapusage
