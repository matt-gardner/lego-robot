import os,resource; os.environ['DRY']='1'
import fast_mix2 as f
a,b,t,n,s=f.turn_rows(); print('singles kept',len(n),'guard closing',sum(0<=r[0]['first']<15 for r in t['single']),'open',sum(r[0]['first']>=30 for r in t['single']),'| GB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9,1))
w=[max(r['rate'] for r in p[1]) for p in a]; print('scenes with stay',len(a),'only slow turns',sum(x<1 for x in w))
