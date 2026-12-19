"""One deferred, new PLACE on a verified I GRASP when AABB clearance is inconclusive. Inside generation lock only."""
from collect import *

def next_carry(*,blocked,eligible):
 if time.time()>=cut or shutil.disk_usage(root).free<40e9:return False
 for proof_path in sorted(root.glob('I*-grasp/native_hold_support.json')):
  d=proof_path.parent;out=root/d.name.replace('grasp','held-place');src=d/'episode.npz';check=d/'check.json';boundary=d/'terminal_hold_geometry_v2.json'
  if out.exists() or not (check.is_file() and boundary.is_file()):continue
  m=json.loads((d/'manifest.json').read_text());g=json.loads(boundary.read_text());proof=json.loads(proof_path.read_text());ch=json.loads(check.read_text());motion=json.loads((d/'episode.motion.json').read_text()).get('from_hold_onset_through_last_observation',{})
  if m['seed'] in blocked or m['seed'] not in eligible:continue
  if not (m.get('result',{}).get('grasp_pass') and ch.get('bit_exact') and g['minimum_height_gain_all_hold_observations_mm']>0 and motion.get('jaw_frame_max_mm',100)<=2 and proof.get('passes') and proof.get('source_sha256')==m['recording_sha256']==sha(src) and proof.get('target_index')==m['target'] and proof.get('exact_replay')):continue
  if time.time()>=cut:return False
  print(now(),'new native-confirmed held PLACE',out.name,flush=True)
  with (root/(out.name+'.log')).open('x') as log:
   try:rc=subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('held_place.py')),str(src),str(out)],cwd=tools,stdout=log,stderr=subprocess.STDOUT,timeout=1800).returncode
   except subprocess.TimeoutExpired:
    f=out/'manifest.json';r=json.loads(f.read_text());r.update(status='probe_timeout',generation_ended=now(),held_outcome='wall_timeout');save(f,r);return True
  assert (out/'manifest.json').exists(),(out,rc);return True
 return False
