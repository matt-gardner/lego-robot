"""Fresh B-range resets. PLACE generation is separate and starts only from a secure grasp."""
import os,sys,time,json,traceback
from pathlib import Path
import shard_c_collect as c
c.OUT=c.D/'outputs/overnight-20261218/B'
c.OUT.mkdir(exist_ok=True)
def main():
 assert c.sha(c.legophys._native.__file__)==c.ID['native_sha256'] and c.sha(c.ROB)==c.ID['robot_sha256'] and c.sha(c.ID['wheel'])==c.ID['wheel_sha256']
 f=c.ROOT/'batch_1750-1789/accepted.json'; a=json.loads(f.read_text());assert len(a['gates'])==4
 seeds=[(int(x['pile'].split('/')[0][5:]),x) for x in a['accepted'] if x['pile']!='seed_01750/pile_0001'];assert seeds[0][0]==1752 and all(1752<=s<=1789 for s,x in seeds)
 lane,n=map(int,sys.argv[1:]);seq=['view','grasp','push','grasp'];
 for epoch in range(1000):
  for j,(s,x) in enumerate(seeds):
   if time.time()>=c.cutoff:return
   if (j+epoch*len(seeds))%n!=lane:continue
   cmd=seq[(j+epoch)%len(seq)];name=f'B-{epoch:03d}-{s}-{cmd}'
   try:c.one(epoch,j,s,f.parent/x['pile'],x,c.sha(f),cmd,name,compact='upright' if cmd=='grasp' else cmd=='push')
   except Exception:traceback.print_exc();time.sleep(2)
if __name__=='__main__':main()
