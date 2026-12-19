"""Read recorded camera samples around a carry guard. No physics steps or grading."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def inspect(d):
 m=json.loads((d/'manifest.json').read_text());r=m['result'];assert r.get('place_guard_abort')=='lost_or_slipping_part_during_carry'
 with (d/'episode.npz').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==m['recording_sha256']
 bounds=json.loads((d/'landing_boundaries.json').read_text())['rows'];start=next(x for x in bounds if x['entering']=='transport');stop=next(x for x in bounds if x['entering']=='rest');T=m['target']
 with np.load(d/'episode.npz',allow_pickle=False) as z:
  t=z['t'];b=z['bodies'][:,T];w=z['links'][:,4];contacts=json.loads(str(z['touch']));ph=z['phase']
  ref=int(np.argmin(abs(t-start['t_s'])));assert abs(t[ref]-start['t_s'])<1e-8
  rel=Rotation.from_quat(np.roll(w[:,3:7],-1,axis=1)).inv().apply(b[:,:3]-w[:,:3]);slip=np.linalg.norm(rel-rel[ref],axis=1)*1000
  jj=np.flatnonzero((t>=start['t_s'])&(ph=='transport'));stop_ids=np.flatnonzero((t>=stop['t_s'])&(ph=='rest'));assert len(jj) and len(stop_ids)
  def row(i):return dict(t_s=float(t[i]),phase=str(ph[i]),shift_from_prefix_mm=float(slip[i]),jaws_in_bin=sorted({int(l) for l,bid in contacts[i] if bid==T+1 and l in (4,5)}))
  rw=Rotation.from_quat(np.roll(w[:,3:7],-1,axis=1));rb=Rotation.from_quat(np.roll(b[:,3:7],-1,axis=1));rr=rw.inv()*rb
  ii=np.r_[ref,jj[jj>ref],stop_ids];cross={}
  for v in (.25,.5,1.,2.,4.):
   below=ii[slip[ii]<=v];after=ii[ii>below[-1]] if len(below) else ii
   if len(after):cross[str(v)]=[row(below[-1]) if len(below) else None,row(after[0])]
  def window(a):
   return dict(start=row(a[0]),end=row(a[-1]),path_mm=float(np.linalg.norm(np.diff(rel[a],axis=0),axis=1).sum()*1000),rotation_path_deg=float(np.rad2deg((rr[a[:-1]].inv()*rr[a[1:]]).magnitude()).sum()))
  groups={}
  for i in ii:
   js=str(row(i)['jaws_in_bin']);groups[js]=groups.get(js,0)+1
  return dict(recording=m['recording_sha256'],sustained_shift_brackets_mm=cross,jaw_bin_counts=groups,rest_windows=[window(stop_ids[t[stop_ids]<stop['t_s']+.25]),window(stop_ids[t[stop_ids]>=t[stop_ids[-1]]-.5])],reference=row(ref),last_carry_samples=[row(i) for i in jj[-5:]],start_rest=row(stop_ids[0]),end_rest=row(stop_ids[-1]),rest_relative_path_mm=float(np.linalg.norm(np.diff(rel[stop_ids],axis=0),axis=1).sum()*1000),level=r.get('level_face'),hover_invoked=r.get('hover_transition') is not None,release=r.get('release_check'),final_xy_mm=r['final_xy_error_mm'],final_face_deg=r.get('declared_face_error_deg'),note='Jaw contacts are unions over observation bins, not per-tick grip or signed force.')
if __name__=='__main__':print(json.dumps(inspect(Path(sys.argv[1])),indent=2))
