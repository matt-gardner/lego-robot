"""Predeclare one clear table destination for 1728/51, checking transport and descent from the measured first lift. No outcome-dependent goal substitution."""
from pathlib import Path
import sys,os,math,json,numpy as np
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import dense_tilt as dt,pile_pick as pp,pp_record as pr
D=Path(sys.argv[1]);d=np.load(D/'mast51_grasp.npz');i=np.argmin(abs(d['t']-7.6));assert abs(d['t'][i]-7.6)<1e-6;pl=json.loads((D/'mast51.fitted.json').read_text());tilt=json.loads(pl['TILT_JSON']);rot=np.asarray(tilt['rot']);w,r=dt._robot();seed=d['q'][i];site=np.array(r.site_pose(w,'grasp',seed.tolist())[:3]);cmd=d['cmd'][round(7.6/.002)-1];refsite=np.array(r.site_pose(w,'grasp',cmd.tolist())[:3]);ref=math.atan2(refsite[1],refsite[0]);pr._CO_REF=ref;obj=d['bodies'][i,51];off=site[:2]-obj[:2];ang=lambda a:np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]]);off=ang(ref-math.atan2(site[1],site[0]))[:2,:2]@off;loc=[pp.shape_points(s) for s in json.loads(str(d['texts']))];part=loc[51]@pp.quat_rot(obj[3:]).T;zp=pp.TABLE_Z-.0005-(obj[2]+part[:,2].min()-site[2]);other=np.vstack([o for k,o in enumerate(pp.world_points(d['bodies'][i],loc)) if k!=51]);tree=cKDTree(other[:,:2]);T0=d['bodies'][0,51];tw0=loc[51]@pp.quat_rot(T0[3:]).T+T0[:3];nomoff=np.array(tilt['contact'])[:2]-(tw0.min(0)[:2]+tw0.max(0)[:2])/2
# Rim from recording is a list of oriented boxes.
rim=json.loads(str(d['rim']));
def ik(pos,h,seed):
 a=math.atan2(pos[1],pos[0])-ref;q,ep,er,ok=r.ik(w,'grasp',list(map(float,pos)),a+h,seed=list(map(float,seed)),desired_rot=(ang(a)@rot).tolist());return (np.array(q[:5]) if ok else None),ep
for angle in (-35,35,-45,45,-55,55,-65,65):
 for rad in (.43,.41,.39,.37,.45):
  g=np.array([rad*np.cos(np.deg2rad(angle)),rad*np.sin(np.deg2rad(angle))]);dst=g+pr._co_off(g,off);a=math.atan2(dst[1],dst[0])-ref;foot=g+(part@ang(a).T)[:,:2];clear=tree.query(foot)[0].min()
  if clear<.02:continue
  if any(np.any(np.all(np.abs((np.column_stack([foot,np.zeros(len(foot))])-c)@pp.quat_rot(q))[:,:2]<np.array(sz[:2])+.004,axis=1)) for c,sz,q in rim):continue
  if pr.place_path(ik,site,off,g,zp,0.,seed)[2] or pr.place_path(ik,refsite,nomoff,g,float(tilt['contact'][2]),0.,cmd)[2]:continue
  rec=dict(goal_xy_m=g.tolist(),goal_env=','.join(repr(float(x)) for x in g),source='pre-action: first-lift reach and footprint checked; frozen, no retarget',obstacle_clearance_mm=clear*1000,reorient=0,transport_rin=.42);(D/'mast51.goal.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec);sys.exit(0)
raise SystemExit('no reachable clear goal in bounded grid')
