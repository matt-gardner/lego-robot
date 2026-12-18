"""One bounded extra PLACE lane: confirmed named holds only, one landing per seed, derived rows <=1 per 4 fresh recordings. Preserve all unsuccessful landings and prevent mass equivalent prefixes."""
from collect import *
cut=datetime.datetime(2026,12,18,15,tzinfo=datetime.timezone.utc).timestamp();logs=root/'held-worker-logs';logs.mkdir(exist_ok=True)
while time.time()<cut:
 ms=[(p.parent,json.loads(p.read_text())) for p in sorted(root.glob('D*/manifest.json'))];derived=[m for _,m in ms if m.get('prefix_from_prior_grasp')];seen={m['seed'] for m in derived};fresh=[(d,m) for d,m in ms if not m.get('prefix_from_prior_grasp') and m['status']=='recorded'];eligible=[]
 for d,m in fresh:
  if m['command']!='grasp' or m['seed'] in seen or not m.get('result',{}).get('grasp_pass') or not (d/'behavior.json').exists() or not json.loads((d/'behavior.json').read_text()).get('behavior_success'):continue
  with np.load(d/'episode.npz') as z:
   if int(np.rint(z['t'][-1]/m['result']['dt']))!=len(z['cmd']):continue
  eligible.append((d,m))
 if not eligible or 4*(len(derived)+1)>len(fresh):time.sleep(20);continue
 d,m=eligible[0];aid=f'DHP-{m["attempt_id"].split("-")[0]}-s{m["seed"]}-place';row=root/aid;log=logs/(aid+'.log');print('start',aid,flush=True)
 if row.exists() or log.exists():raise RuntimeError('unexpected preexisting claim '+aid)
 try:
  with log.open('x') as out:rc=subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('held_place.py')),str(d/'episode.npz'),str(row)],cwd=repo,stdout=out,stderr=subprocess.STDOUT,timeout=1400).returncode
 except subprocess.TimeoutExpired:rc=124
 f=row/'manifest.json';r=json.loads(f.read_text());r['generation_log']=str(log.relative_to(root));r['returncode']=rc
 if rc==124:r['status']='held_carry_timeout' if (row/'prefix_replay.json').exists() else 'held_prefix_or_plan_timeout';r['generation_ended']=now()
 save(f,r);print('finish',aid,r['status'],r.get('held_outcome'),rc,flush=True)
