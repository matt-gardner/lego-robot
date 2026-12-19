"""Read-only attribution of observed PLACE drift. Requires an existing completed, exact replay."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation


def first_sustained(error, threshold):
    """First sample of the last uninterrupted above-threshold run (inclusive)."""
    below = np.flatnonzero(np.asarray(error) <= threshold)
    i = int(below[-1] + 1) if len(below) else 0
    return i if i < len(error) else None


def inspect(row):
    read = lambda f: json.loads((row/f).read_text())
    check = read('check.json')
    assert check['bit_exact'] and check['replay_energy_checked']
    m, decl, replay = read('manifest.json'), read('ordinary_place_command.json'), read('ordinary_replay_endpoint.json')
    with (row/'episode.npz').open('rb') as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
    assert digest == m['recording_sha256'] == replay['recording_sha256']
    assert hashlib.sha256((row/'ordinary_place_command.json').read_bytes()).hexdigest() == replay['command_sha256'] == m['ordinary_place_command_sha256']
    result = m['result']; dt = result['dt']; goal = np.asarray(decl['xy_goal_m']); target = m['target']
    bounds = read('landing_boundaries.json')['rows']; entry = next(r for r in bounds if r['entering']=='place'); seat = result['seating_feedback'][0]
    with np.load(row/'episode.npz',allow_pickle=False) as z:
        t = z['t']; ticks = np.rint(t/dt).astype(int); assert np.allclose(ticks*dt,t,atol=1e-8,rtol=0) and np.all(np.diff(ticks)>0)
        ii = np.flatnonzero((ticks >= round(entry['t_s']/dt)) & (ticks <= round(seat['t']/dt)) & (z['phase']=='place'))
        assert len(ii)>1 and np.all(np.diff(ii)==1)
        target_poses = z['bodies'][ii,target]; wrist_poses = z['links'][ii,4]; touch = json.loads(str(z['touch']))
    b, w = target_poses[:,:3], wrist_poses[:,:3]; rot = lambda a: Rotation.from_quat(np.roll(a[:,3:7],-1,axis=1))
    rw, rb = rot(wrist_poses), rot(target_poses)
    rel = rw.inv().apply(b-w); rel_rot = rw.inv()*rb
    rigid = w + rw.apply(np.broadcast_to(rel[0],rel.shape))
    err = np.linalg.norm(b[:,:2]-goal,axis=1)*1000
    def describe(k):
        j = int(ii[k]); return dict(obs_row=j,completed_tick=int(ticks[j]),t_s=float(t[j]),goal_error_mm=float(err[k]),
            brick_delta_xyz_mm=((b[k]-b[0])*1000).tolist(),link4_delta_xyz_mm=((w[k]-w[0])*1000).tolist(),
            rigid_carried_delta_xyz_mm=((rigid[k]-rigid[0])*1000).tolist(),brick_minus_rigid_xyz_mm=((b[k]-rigid[k])*1000).tolist(),
            jaw_frame_translation_mm=float(np.linalg.norm(rel[k]-rel[0])*1000),jaw_frame_rotation_deg=float(np.rad2deg((rel_rot[0].inv()*rel_rot[k]).magnitude())),
            named_jaws_seen_in_preceding_bin=sorted({int(l) for l,bid in touch[j] if int(bid)==target+1 and l in (4,5)}))
    groups={}
    for k,j in enumerate(ii):
        js=tuple(sorted({int(l) for l,bid in touch[j] if int(bid)==target+1 and l in (4,5)})); groups[str(js)]=groups.get(str(js),0)+1
    brackets={}
    for threshold in (2,5,10):
        k=first_sustained(err,threshold)
        brackets[str(threshold)] = None if k is None else dict(before=describe(k-1) if k else None,first_above=describe(k))
    return dict(id=m['attempt_id'],source_sha256=digest,exact_replay=True,dt_s=dt,goal_xy_m=goal.tolist(),level=result.get('level_face'),
        fallback_invoked=result.get('hover_transition') is not None,release_check=result.get('release_check'),descent_entry=entry,first_seat=seat,
        observation_count=len(ii),reference='First recorded place observation at/after exact descent entry, not an interpolated wrist pose.',
        method='Link 4 is the recorded gripper/wrist carrier used in the original in-jaw diagnostic. Rigid prediction holds the brick-to-link transform fixed at the reference. Residual is measured brick minus rigid prediction, not a force estimate. Contact IDs are unions over observation bins, not continuous per-tick force or grip proof.',
        first_obs=describe(0),last_obs_before_seat=describe(-1),sustained_threshold_brackets_mm=brackets,jaw_bin_counts=groups,
        first_above_10mm=next((describe(k) for k,v in enumerate(err) if v>10),None),
        highest_brick_observation=describe(int(np.argmax(b[:,2]))),
        incomplete_two_jaw_bins=[describe(k) for k in range(len(ii)) if len(describe(k)['named_jaws_seen_in_preceding_bin'])!=2])


if __name__=='__main__':
    print(json.dumps(inspect(Path(sys.argv[1])),indent=2,allow_nan=False))
