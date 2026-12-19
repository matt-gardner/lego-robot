"""Read-only acceptance report for a single isolated repaired-route trial; never starts physics."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

SOURCE=Path('/mnt/dockyard/lego-robot-data/outputs/day-20261218/H-continuous-001/H-c001-1950-grasp/episode.npz')
PIN='ad55ac3bb67f3d9b6f22ca50c9bb2a3b91eff05dd9905d4df1b8dc30f7aa0756'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def report(trial):
    assert sha(SOURCE)==PIN and sha(trial)!=PIN
    with np.load(SOURCE,allow_pickle=False) as a,np.load(trial,allow_pickle=False) as b:
        ra,rb=(json.loads(str(z['result'])) for z in (a,b));assert int(a['target'])==int(b['target'])==34 and ra['part']==rb['part']=='3003p13'
        for k in ('pile','robot_sha256','legophys_config','dt','goal_xy_m'):assert ra[k]==rb[k],k
        for k in ('OFFX','OFFY','PILE_YAW_DEG','OPEN_FRAC','JAW_PARALLEL','GOAL'):assert ra['env'][k]==rb['env'][k],k
        assert np.array_equal(a['texts'],b['texts']) and np.array_equal(a['rim'],b['rim']);na=int(np.count_nonzero(a['tick_phase']=='settle'));nb=int(np.count_nonzero(b['tick_phase']=='settle'));assert na==nb and np.array_equal(a['cmd'][:na],b['cmd'][:nb]);ia=a['t']<=na*ra['dt']+1e-8;ib=b['t']<=nb*rb['dt']+1e-8
        for k in ('t','q','links','bodies'):assert np.array_equal(a[k][ia],b[k][ib]),k+' initial/settled mismatch'
        vc=rb['validation_contact_ticks']; phases=b['tick_phase'];
        for phase in ('approach','descend','close','lift','hold'): assert vc.get(phase,{}).get('ticks',0)==int(np.count_nonzero(phases==phase)),phase
        return dict(trial_sha256=sha(trial),source_sha256=PIN,quota_credit=False,same_target_and_scene_through_settle=True,target_part=rb['part'],target_index=34,old_heading_deg=ra['heading_deg'],trial_heading_deg=rb['heading_deg'],routes=rb['pickup_heading_checks'],original_lift_mm=ra['lift_mm'],trial_lift_mm=rb['lift_mm'],preclose_other_jaw_ticks=sum(vc[k]['other_jaw_ticks'] for k in ('approach','descend')),lift_contacts=vc['lift'],hold_contacts=vc.get('hold'),hold_motion=rb.get('grasp_hold'),pickup_original_grade=bool(rb.get('grasp_pass')),note='Two-jaw counts are same-tick contacts, not forces. A missing hold is a miss, not a PLACE result.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('trial',type=Path);print(json.dumps(report(parser.parse_args().trial),indent=2))
