"""One priority regression on a proved, non-held-out continuous-run hold, acquiring the normal generation lock at a batch boundary. Then continue the ordinary collector."""
import fcntl,os,subprocess,sys,json,time
from pathlib import Path
from collect import root,history_root,base,sha,continuous,repo,tools

def main():
 assert continuous
 cases={'1846':('I00015-s1846-b111',111,'Iab1846v2-s1846-b111-held-place'),'1929':('I00087-s1929-b52',52,'Iab1929v3-s1929-b52-held-place')};key=sys.argv[1] if len(sys.argv)>1 else '1846';stem,target,new=cases[key];seed=int(key);controlled=sys.argv[2:]==['--level-contract'];assert not sys.argv[2:] or controlled
 if controlled:new=f'Icontrolled-s{seed}-b{target}-level-v1-held-place'
 d=root/(stem+'-grasp');old=root/(stem+'-held-place');out=root/new;read=lambda path:json.loads(path.read_text());m=read(d/'manifest.json');earlier=read(old/'manifest.json');assert m['seed']==seed and m['target']==target and m['command']=='grasp' and read(d/'check.json')['bit_exact'] and read(d/'native_hold_support.json')['passes'];src=d/'episode.npz';assert sha(src)==m['recording_sha256']==earlier['prefix_sha256'] and not earlier['result']['placed'] and not out.exists();frozen=read(base/'outputs/validation-next20-20261218/manifest.json');assert frozen['complete'] and len(frozen['entries'])==20 and seed not in frozen['excluded_from_training_seeds'] and f'list26:seed_{seed:05d}' not in read(history_root/'validation-intake/family-exclusions.json')['families']
 print('queued same-hold/same-goal trial',out.name,'waiting for normal generation batch boundary',flush=True)
 with (root/'generation.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);assert not out.exists();env=dict(os.environ,DAY_I_PAIRED_REFERENCE=str(old/'manifest.json'));print('exclusive lane: starting',out.name,flush=True)
  if controlled:
   from level_contract import RULE
   env['DAY_I_LEVEL_CONTRACT']=RULE
  with (root/(out.name+'.log')).open('x') as log:
   try:rc=subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('held_place.py')),str(src),str(out)],cwd=tools,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=2400).returncode
   except subprocess.TimeoutExpired:
    from collect import now,save
    f=out/'manifest.json';r=read(f);r.update(status='probe_timeout',generation_ended=now(),held_outcome='wall_timeout');save(f,r);rc=124
  print('paired trial ended:',rc,read(out/'manifest.json')['status'],flush=True)
 os.execv(sys.executable,[sys.executable,'-u',str(Path(__file__).with_name('collect.py'))])
if __name__=='__main__':main()
