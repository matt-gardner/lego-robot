import json,sys,collections
R=json.load(open('/tmp/planner/approach.json'));A={json.loads(l)['attempt']:json.loads(l) for l in open('/mnt/data/lego-planner-takeover/attempts/attempts.jsonl')}
def pick(g,key,fr):
    g=sorted(g,key=lambda r:(r[key],r['name']));return [g[min(len(g)-1,int(f*len(g)))] for f in fr]
W=lambda k,ok,t=None:[r for r in R if r['kind']==k and r['success']==ok and (t is None or (r['furthest']=='never touched the piece')==t)]
P=[('whole, never touched',W('whole',False,True),'closest_mm',(.25,.5,.75)),('whole, touched',W('whole',False,False),'closest_mm',(.33,.67)),('late, failed',W('late',False),'closest_mm',(.5,)),('late beside, failed',W('late beside',False),'closest_mm',(.33,.67)),('whole, succeeded',W('whole',True),'T',(.5,)),('late beside, succeeded',W('late beside',True),'T',(.5,))]
for n,g,k,f in P:
    for r in pick(g,k,f): print(r['name'],'|',n,'|',len(g),'| closest %.0f'%r['closest_mm'],'pieces',r['pieces'],'reach %.0f'%r['reach'],r['furthest'],A[r['name']]['trajectory'],A[r['name']]['decisions'],A[r['name']]['beside_mm'])
