import json,numpy as np
s=json.load(open('scores-big.json')); w=json.load(open('score/windows.json'))
for k,v in s.items(): print(k,{a:b for a,b in v.items() if a!='windows'})
def E(n): return np.mean([v['windows'] for k,v in s.items() if k.split('/')[0]==n],0)
g,b=E('G'),E('B500'); c=np.array([x['command'] for x in w]); r=np.array([x['recording'] for x in w])
print('G against itself, two halves of its draws, middle difference by window',np.median(np.abs(np.array(s['G/0']['windows'])-np.array(s['G/1']['windows']))).round(2))
for k in ('grasp','place','push','view'):
    m=c==k; d=b[m]-g[m]; print(k,'G',g[m].mean().round(3),'B500',b[m].mean().round(3),'change 10/25/50/75/90',np.percentile(d,[10,25,50,75,90]).round(2),'worse in',(d>0).mean().round(2),'without the 5 worst',np.sort(d)[:-5].mean().round(3))
m=np.flatnonzero(c=='grasp'); by={}
for i in m: by.setdefault(r[i],[]).append(i)
for x in sorted(((np.mean(b[i]-g[i]),n,[w[j]['tick'] for j in i],g[i].round(1).tolist(),b[i].round(1).tolist()) for n,i in by.items()),reverse=True): print(f'{x[0]:+.2f}',*x[1:])
