"""Read saved per-native-tick opening telemetry and synchronized observation poses. No stepping."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from descent_evidence import first_sustained

def inspect(d):
 read=lambda n:json.loads((d/n).read_text());m=read('manifest.json');r=m['result'];decl=read('ordinary_place_command.json');op=read('opening_transfer.json');g=np.array(decl['xy_goal_m']);T=m['target'];dt=r['dt']
 with (d/'episode.npz').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==m['recording_sha256']
 assert hashlib.sha256((d/'ordinary_place_command.json').read_bytes()).hexdigest()==op['command_sha256']==m['ordinary_place_command_sha256'];ss=[r['pre_open_measured'],*op['rows']];k=np.rint(np.array([s['t_s'] for s in ss])/dt).astype(int);assert np.all(np.diff(k)==1)
 def item(i):
  s=ss[i];return [int(k[i]),round(s['t_s'],3),round(s['xy_error_mm'],4),round(s['signed_face_from_vertical_deg'],3),s['named_jaws'],round(s['static_weight_fraction'],4),round(s['gap_mm'],4)]
 def bracket(key,th):
  i=first_sustained([s[key] for s in ss],th);return [item(i-1),item(i)] if i is not None and i>0 else None
 jaws=[tuple(s['named_jaws']) for s in ss];load=np.array([s['static_weight_fraction'] for s in ss]);bound=[0,*[i for i in range(1,len(ss)) if jaws[i]!=jaws[i-1]],len(ss)];runs=[[int(k[i]),int(k[j-1]),list(jaws[i])] for i,j in zip(bound[:-1],bound[1:])];positive=np.flatnonzero(load>0)
 with np.load(d/'episode.npz',allow_pickle=False) as z:
  t=z['t'];ticks=np.rint(t/dt).astype(int);idx=np.flatnonzero((ticks>=k[0])&(ticks<=k[-1]));B=z['bodies'][idx,T];L=z['links'][idx];cmd=z['cmd'][k[0]:k[-1]];assert np.all(z['tick_phase'][k[0]:k[-1]]=='release');assert np.allclose(np.linalg.norm(B[:,:2]-g,axis=1)*1000,[ss[i-k[0]]['xy_error_mm'] for i in ticks[idx]])
 rot=lambda p:R.from_quat(np.roll(p[:,3:7],-1,axis=1));ref=0;robot=Path(r['robot_file']);assert hashlib.sha256(robot.read_bytes()).hexdigest()==m['robot_sha256'];site=json.loads(robot.read_text())['sites']['grasp'];assert site['link']==4
 def poses(j):
  W=L[:,j];rw=rot(W);rel=rw.inv().apply(B[:,:3]-W[:,:3]);relrot=rw.inv()*rot(B);rigid=W[:,:3]+rw.apply(np.broadcast_to(rel[0],rel.shape));p=W[:,:3]+rw.apply(site['xyz_m']) if j==4 else W[:,:3];return W,rw,rigid,relrot,p
 def obs(i,j=4):
  W,rw,rigid,relrot,p=poses(j);return dict(t_s=float(t[idx[i]]),tick=int(ticks[idx[i]]),brick_delta_mm=np.round((B[i,:3]-B[0,:3])*1000,3).tolist(),link_origin_delta_mm=np.round((W[i,:3]-W[0,:3])*1000,3).tolist(),link_rotation_deg=round(float(np.rad2deg((rw[0].inv()*rw[i]).magnitude())),3),site_or_link5_delta_mm=np.round((p[i]-p[0])*1000,3).tolist(),rigid_delta_mm=np.round((rigid[i]-rigid[0])*1000,3).tolist(),residual_mm=np.round((B[i,:3]-rigid[i])*1000,3).tolist(),relative_rotation_deg=round(float(np.rad2deg((relrot[0].inv()*relrot[i]).magnitude())),3))
 cross=first_sustained([s['xy_error_mm'] for s in ss],10);j=int(np.searchsorted(ticks[idx],k[cross]));return dict(sha=m['recording_sha256'],fields='tick,seconds,xy_mm,face_deg,jaws,signed_table_weight_fraction,gap_mm',xy={str(th):bracket('xy_error_mm',th) for th in [2,5,10]},face5=bracket('signed_face_from_vertical_deg',5),jaw_runs=runs,first_table=item(positive[0]) if len(positive) else None,peak_table=item(np.argmax(load)),empty_and_positive=sum(not s['named_jaws'] and s['static_weight_fraction']>0 for s in ss),other_piece_ticks=sum(s['other_piece_contact'] for s in ss),nominal_joint_range_deg=np.round(np.rad2deg(np.ptp(cmd,axis=0)),4).tolist(),reference_s=float(t[idx[0]]),last_s=float(t[idx[-1]]),n=len(idx),around_10mm=[obs(i) for i in (j-1,j)],last_link4=obs(-1),last_link5=obs(-1,5),max_measured_site_xy_mm=float(np.linalg.norm((poses(4)[-1]-poses(4)[-1][0])[:,:2],axis=1).max()*1000),terminal=item(-1),rest=dict(path_mm=r['terminal_rest_path_mm'],rotation_deg=r['terminal_rest_rotation_deg']))
if __name__=='__main__':print(json.dumps(inspect(Path(sys.argv[1])),indent=2))
