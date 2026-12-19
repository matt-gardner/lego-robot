"""Opt-in prospective level-face PLACE contract; never reinterpret an undeclared recording."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull,QhullError
RULE='place.signed-axis-level.v1'
ORDINARY_RULE='place.stable-resting-face.v1'

def ordinary_grade(*,xy,face,height,speed,preopen,cleared,withdrawn,rest_path,rest_rot,abort):
 return bool(not abort and preopen and cleared and withdrawn and xy<=10. and face<=5. and abs(height)<=1. and speed<=.001 and rest_path<=1. and rest_rot<=1.)

def stable_face_options(points,com,R):
 from level_face import face_angle
 out=[]
 for axis in range(3):
  for sign in (-1,1):
   support=footprint(points,com,axis,sign)
   if support['stable']:out.append((face_angle(R,axis,sign),axis,sign,support))
 return sorted(out,key=lambda item:(item[0],-item[3]['com_margin_mm']))

def footprint(points,com,axis,sign):
 pts=np.asarray(points,float);z=sign*pts[:,axis];plane=z.min();ij=[i for i in range(3) if i!=axis];xy=pts[z<=plane+.00005][:,ij];margin=None
 try:
  planes=ConvexHull(xy).equations;margin=float(-np.max(planes[:,:2]@np.asarray(com)[ij]+planes[:,2]))
 except (QhullError,ValueError):pass
 return dict(bottom_band_m=.00005,points_in_band=len(xy),com_margin_mm=None if margin is None else margin*1000,stable=margin is not None and margin>=.0005)

def declaration(m,face,goal,support,path):
 assert support['stable'] and path and all(x['pose_reachable'] for x in path);assert path[-1]['height_m']<=0 and max(abs(np.diff([x['height_m'] for x in path])),default=0)<=.002000001
 return dict(orientation_rule_id=RULE,command='place',experiment_id=m['attempt_id'],source_prefix_sha256=m['prefix_sha256'],target_index=m['target'],target_part=m['part'],signed_up_axis=face[0],signed_up_sign=face[1],landing_plane='table',desired_world_up=[0,0,1],xy_goal_m=list(map(float,goal)),xy_tolerance_mm=10.,face_level_tolerance_deg=5.,table_rest_height_tolerance_mm=1.,yaw='free',rest_min_s=.5,rest_translation_path_max_mm=1.,rest_rotation_path_max_deg=1.,rest_speed_max_m_s=.001,static_weight_fraction_range=[.98,1.02],max_nonstatic_vertical_force_N=.001,level_support_polygon=support,descent_ik=path,declared_before_first_control=True,legacy_grader_unchanged=True)

def recorded_endpoint(C,z):
 from scipy.spatial.transform import Rotation
 T=int(z['target']);assert T==C['target_index'] and z['phase'][-1]=='rest' and np.array_equal(z['goal'][:2],C['xy_goal_m']);p=z['bodies'][-1,T];quat=np.asarray(p[3:7],float);assert abs(np.linalg.norm(quat)-1)<1e-6
 R=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix();co=float(C['signed_up_sign']*R[2,C['signed_up_axis']]);return dict(observed_xy_error_mm=float(np.linalg.norm(p[:2]-C['xy_goal_m'])*1000),observed_face_error_deg=float(np.rad2deg(np.arccos(np.clip(co,-1,1)))),observed_time_s=float(z['t'][-1]))

def adjudicate(d):
 from collect import sha,save
 f=d/'controlled_level_command.json';out=d/'controlled_level_outcome.json'
 if out.exists():return json.loads(out.read_text())
 if not f.exists() or not all((d/k).is_file() for k in ('check.json','terminal_rest_interval.json','terminal_rest_support.json','release_withdraw_rest.json','episode.npz')):return None
 C=json.loads(f.read_text());m=json.loads((d/'manifest.json').read_text());assert C['orientation_rule_id']==RULE and sha(f)==m['controlled_level_command_sha256'] and C['source_prefix_sha256']==m['prefix_sha256'] and C['xy_goal_m']==m['declared_goal_xy_m'] and C['experiment_id']==m['attempt_id']
 load=lambda n:json.loads((d/n).read_text());r=m['result'];sup=load('terminal_rest_support.json');rest=load('terminal_rest_interval.json');ch=load('check.json');b=load('release_withdraw_rest.json');assert sup['source_sha256']==m['recording_sha256']==sha(d/'episode.npz');assert C['signed_up_axis']==m['declared_landing_face']['local_up_axis'] and C['signed_up_sign']==m['declared_landing_face']['sign'];gates=dict(bit_exact=ch.get('bit_exact') is True,release=not r.get('place_guard_abort') and r.get('verified_load_before_open') is True,prefix=all(b.get(k) is True for k in ('prefix_exact','frozen_goal','held_through_carry','at_release','cleared','rest_without_arm','rest_settled')),xy=r['final_xy_error_mm']<=C['xy_tolerance_mm'],face=r['final_up_face_tilt_deg']<=C['face_level_tolerance_deg'],height=abs(r['final_z_above_rest_mm'])<=C['table_rest_height_tolerance_mm'],settled=rest['terminal_path_mm']<=C['rest_translation_path_max_mm'] and rest['terminal_rotation_path_deg']<=C['rest_rotation_path_max_deg'] and r['final_speed_m_s']<=C['rest_speed_max_m_s'],support=sup['duration_s']>=C['rest_min_s'] and sup['ticks_with_upward_static_impulse']==sup['post_withdrawal_rest_ticks'] and C['static_weight_fraction_range'][0]<=sup['mean_static_fraction_of_weight']<=C['static_weight_fraction_range'][1] and sup['max_abs_nonstatic_force_N']<=C['max_nonstatic_vertical_force_N'])
 with np.load(d/'episode.npz',allow_pickle=False) as z:obs=recorded_endpoint(C,z)
 gates['observed_xy']=obs['observed_xy_error_mm']<=C['xy_tolerance_mm'];gates['observed_signed_face']=obs['observed_face_error_deg']<=C['face_level_tolerance_deg']
 res=dict(rule_id=RULE,command_sha256=sha(f),recording_sha256=m['recording_sha256'],separate_controlled_success=all(gates.values()),gates=gates,observed_endpoint=obs,legacy_original_grade=r['placed'],legacy_grade_unchanged=True,original_energy_reasons=ch.get('reasons'));save(out,res);return res

if __name__=='__main__':
 import sys
 print(json.dumps(adjudicate(Path(sys.argv[1])),indent=2))
