"""Share of far pieces and of piles with pieces laid aside among the makers' answers since a UTC time today. usage: share.py HH:MM (after far_count.py)"""
import json,sys,time,calendar,collections
W='/mnt/data/lego-planner-takeover/'
A={r['trajectory']:r['away_mm'] for r in map(json.loads,open(W+'work/sight-sets/away-all.jsonl'))}
t0=calendar.timegm(time.strptime(time.strftime('%Y-%m-%d ',time.gmtime())+sys.argv[1],'%Y-%m-%d %H:%M'))
c=collections.defaultdict(list);p=collections.Counter()
for r in map(json.loads,open(W+'loop/answered.jsonl')):
    if r['source']=='mass' and r['made_at']>t0 and not r.get('line') and r['trajectory'] in A:
        s=(r.get('recording_id') or '').split('-stand')[-1].split('-')[0][:3]; c[s].append(A[r['trajectory']]); p[s]+=bool(r.get('peeled'))
for name,some in (('single',[s for s in c if s not in('551','601','900')]),('after empty',[s for s in c if s in('551','601')])):
    L=[a for s in some for a in c[s]]; print(name,len(L),'from 280',sum(a>=280 for a in L),'from 300',sum(a>=300 for a in L),'laid aside',sum(p[s] for s in some),{s:len(c[s]) for s in some})
