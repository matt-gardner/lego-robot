"""One priority regression on a proved, non-held-out continuous-run hold, acquiring the normal generation lock at a batch boundary. Then continue the ordinary collector."""
import fcntl,os,subprocess,sys,json,time
from pathlib import Path
from collect import root,history_root,base,sha,continuous,repo,tools

def main():
 assert continuous
 d=root/'I00015-s1846-b111-grasp';old=root/'I00015-s1846-b111-held-place';out=root/'Iab1846v2-s1846-b111-held-place';read=lambda path:json.loads(path.read_text());m=read(d/'manifest.json');earlier=read(old/'manifest.json');assert m['seed']==1846 and m['target']==111 and m['command']=='grasp' and read(d/'check.json')['bit_exact'] and read(d/'native_hold_support.json')['passes'];src=d/'episode.npz';assert sha(src)==m['recording_sha256']==earlier['prefix_sha256'];assert earlier['result']['place_guard_abort']=='excessive_table_load';frozen=read(base/'outputs/validation-next20-20261218/manifest.json');assert frozen['complete'] and len(frozen['entries'])==20 and 1846 not in frozen['excluded_from_training_seeds'] and 'list26:seed_01846' not in read(history_root/'validation-intake/family-exclusions.json')['families']
 print('queued same-hold/same-goal v2 trial; waiting for normal generation batch boundary',flush=True)
 with (root/'generation.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);assert not out.exists();env=dict(os.environ,DAY_I_PAIRED_REFERENCE=str(old/'manifest.json'));print('exclusive lane: starting',out.name,flush=True)
  with (root/(out.name+'.log')).open('x') as log:
   try:rc=subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('held_place.py')),str(src),str(out)],cwd=tools,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=2400).returncode
   except subprocess.TimeoutExpired:
    from collect import now,save
    f=out/'manifest.json';r=read(f);r.update(status='probe_timeout',generation_ended=now(),held_outcome='wall_timeout');save(f,r);rc=124
  print('paired trial ended:',rc,read(out/'manifest.json')['status'],flush=True)
 os.execv(sys.executable,[sys.executable,'-u',str(Path(__file__).with_name('collect.py'))])
if __name__=='__main__':main()
