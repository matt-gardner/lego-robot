"""Read-only requested-action provenance for the five trainer-owner-selected H PLACE originals. No world stepping."""
import hashlib,json
from pathlib import Path
import numpy as np
import legophys
from legophys import robot_file

ROOT=Path('/mnt/dockyard/lego-robot-data/outputs');H=ROOT/'day-20261218/H'
PINS={'H-held001-1721-place':'e58b6f41e2c5e0ab32220e4e5263c9e18e1e5cbecb1813e6913409baa350462d','H-held003-1722-place':'2c10d5008966af481686c95b4a892e519f271cd4e052485a81b51b3f91ac6fee','H-held010-1776-place':'db3bccc8455d492fb9baf58ff348454973f4839018be703292b5e31b4c0a84ae','H-held011-1781-place':'e3ebdab1982d1f1a72962345f023b3cc897795abe436dd6f934b7cf04e1a5295','H-held014-1784-place':'f5675f309249da6668d7a49478d30101ce8256af78ae3f0f8ad95a858a8ebf10'}

def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()

def main():
    rows=json.loads((ROOT/'entity-campaign-sources-20261219-a/sources.json').read_text()); pop={r['id']:r['recording_sha256'] for r in rows if r['shard']=='H' and r['command']=='place' and r['behavior_confirmed_any'] and r['holdout_excluded'] is False};assert pop==PINS
    for id,pin in PINS.items():
        d=H/id;m=json.loads((d/'manifest.json').read_text()); src=d/'episode.npz';assert sha(src)==pin==m['recording_sha256'] and sha(Path(legophys._native.__file__))==m['native_sha256']; pref=H/m['secure_grasp_prefix']/'episode.npz'; assert sha(pref)==m['prefix_sha256'];rf=Path(m['env']['ROBOT_FILE']);assert sha(rf)==m['robot_sha256'];w,_=robot_file.load(str(rf));
        with np.load(src,allow_pickle=False) as z,np.load(pref,allow_pickle=False) as p,np.load(d/'native_causal.npz') as c,np.load(d/'episode.applied.npz') as a:
            cmd=z['cmd'];N=len(cmd);n=m['prefix_ticks'];assert cmd.shape==(N,6) and np.isfinite(cmd).all() and np.array_equal(cmd[:n],p['cmd']);ticks=c['obs_to_tick'];prev=c['previous_control_index'];mask=c['has_previous_applied'];ap=a['applied_joint_setpoints_rad'];hist=c['previous_applied_joint_setpoints_rad'];q=c['joint_q_rad'];qd=c['joint_qdot_rad_s'];dt=float(c['dt_s']);assert dt==.002 and np.array_equal(ticks,np.rint(z['t']/dt).astype(int)) and ticks[0]==0 and ticks[-1]==N and (np.diff(ticks)>0).all() and np.array_equal(q[ticks],z['q']) and qd.shape==q.shape==(N+1,6) and np.isfinite(qd).all();assert np.array_equal(prev,np.arange(N+1)-1) and np.array_equal(mask,prev>=0) and np.all(hist[0]==0) and np.array_equal(hist[1:],ap)
            # Deterministic target-only algebra on the pinned robot model, not another simulation or an independent raw log.
            unique,inv=np.unique(cmd,axis=0,return_inverse=True); ff=unique.copy()
            for i,target in enumerate(unique):
                grav,kp=w.arm_gravity_torque(target.tolist());ff[i,:5]+=np.asarray(grav[:5])/kp
            assert np.array_equal(ff[inv],ap) and len(z['tick_phase'])==N;assert np.any(cmd!=ap)
            print(json.dumps(dict(id=id,sha256=pin,recorder_commit=m['source_commit'],N=N,frames=len(ticks),actionable_obs=int(sum(ticks<N)),prefix_ticks=n,suffix_ticks=N-n,cmd_dtype=str(cmd.dtype),cmd_bytes_sha256=hashlib.sha256(cmd.tobytes(order='C')).hexdigest(),prefix_bitwise=True,all_ticks_ff_exact=True,all_previous_applied_exact=True,terminal_tick_without_next_action=int(ticks[-1]))))
if __name__=='__main__':main()
