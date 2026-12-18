"""Read-only C prefix search; diagnostics exclusively in F, never count a C pickup as a new F GRASP."""
import json,itertools,sys
from shard_c_collect import *
from shard_f_terminal import audit
active={x[2]:x for x in itertools.takewhile(lambda x:x[0]==0,jobs())};files=[(f.parent,json.loads(f.read_text())) for area in (OUT,OUT.parent/'C') for f in area.glob('*/manifest.json')];used={(m['seed'],m.get('target_index')) for d,m in files if m['command']=='place'};skip={m.get('secure_grasp_prefix') for d,m in files};results=[];diag=OUT/'c_prefix_audits';diag.mkdir(exist_ok=True)
for d,m in files:
 if d.parent!=OUT.parent/'C' or m['command']!='grasp' or not m.get('original_behavior_pass') or d.name in skip or (m['seed'],m['target_index']) in used:continue
 assert m['seed'] in active and active[m['seed']][5]==m['accepted_list_sha256'] and str(active[m['seed']][3])==m['pile'];assert sha(d/'episode.npz')==m['recording_sha256'] and sha(Path(m['pile'])/'pile.json')==m['pile_sha256'];rep=audit(d,diag/(d.name+'.json'))
 with np.load(d/'episode.npz') as z:
  r=json.loads(str(z['result']));T=int(z['target']);t=z['t'];b=z['bodies'];zaxis=p.quat_rot(b[-1,T,3:])[2];zi=p.quat_rot(b[np.argmin(abs(t-.5)),T,3:])[2];idx=int(np.argmax(abs(zi)));held_face=np.rad2deg(np.arccos(np.clip(np.sign(zi[idx])*zaxis[idx],-1,1))); tilt=r.get('pre_pick_up_face_tilt_deg');
  results.append(dict(id=d.name,seed=m['seed'],part=m['target_part'],index=m['target_index'],recording_sha256=m['recording_sha256'],hold_verified=rep['physical_terminal_hold'],min_gap_mm=rep['full_hold_minimum_support_gap_mm'],contacts=rep['full_hold_jaw_intervals'],n=rep['full_hold_observations'],both=rep['full_hold_both_jaws_intervals'],pre_pick_face_tilt_deg=tilt,held_face_tilt_deg=float(held_face),count=m['coverage']['pile_count']))
results.sort(key=lambda z:(not z['hold_verified'],z['pre_pick_face_tilt_deg']>10,z['held_face_tilt_deg'],z['count']));save(diag/'eligible.json',results);print(json.dumps(results,indent=2))
