"""Recordings that were refused more than 5 hours ago, and that no list names. usage: refused.py [--do]"""
import json,os,re,subprocess,sys,time,shutil
E='/mnt/data/lego-planner-takeover/'
L=[json.loads(l) for l in open(E+'work/loop-worker/left-out.jsonl')]
F={r['folder']:r for r in L if r['folder'].startswith((E+'work/loop-worker/',E+'work/stand-mass/seed-'))}
F={f:r for f,r in F.items() if os.path.isdir(f) and time.time()-os.path.getmtime(f)>5*3600}
named=set()
cmd="cd %s; { find results loop corrections other-commands new-piles work -maxdepth 4 -type f \\( -name '*.json' -o -name '*.jsonl' -o -name '*.txt' -o -name '*.npz.txt' \\) -not -name left-out.jsonl -not -path '*/states/*' -not -path '*/looked/*' -not -name trajectory.json -print0; } | nice -n 15 xargs -0 grep -IohE 'traj_[0-9a-f]{20}' | sort -u"%E
named=set(subprocess.run(['bash','-c',cmd],capture_output=True,text=True).stdout.split())
print('names in lists',len(named),'refused, old, there',len(F))
keep={f for f in F if os.path.basename(f) in named}; go=[f for f in F if f not in keep]
size=sum(os.path.getsize(os.path.join(f,n)) for f in go for n in os.listdir(f))
import collections
print('named',len(keep),collections.Counter(F[f]['why'][:40] for f in keep).most_common(6)); print('to delete',len(go),round(size/1e9,2),'GB',collections.Counter(F[f]['why'][:40] for f in go).most_common(8))
ans={json.loads(l)['trajectory'].split('/')[1] for l in open(E+'loop/answered.jsonl')}; print('of these handed over (a copy):',sum(os.path.basename(f) in ans for f in go))
if '--do' in sys.argv:
    for f in go: shutil.rmtree(f)
    open(E+'results/clean-up-done.txt','a').write(time.strftime('%Y-%m-%d %H:%M:%S ',time.gmtime())+f'{len(go)} recordings in work/loop-worker and work/stand-mass/seed-*: refused over 5 hours before, never handed over, named by no list but work/loop-worker/left-out.jsonl, which stays; {size/1e9:.1f} GB (21f1f7ff)\n')
