"""Bind named PLACE release/support fields to original source bytes. No replay or regrading of energy."""
import argparse
from pathlib import Path
import numpy as np
from so101.control_model.dense_tape import read,write,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('outputs',type=Path);p.add_argument('out',type=Path);a=p.parse_args();rows=[];root=a.outputs/'day-20261218/I/continuous-001'
    for rid in ('I00026-s1863-b103-held-place','I00056-s1896-b89-held-place','I00057-s1897-b113-held-place','Iab1846v2-s1846-b111-held-place'):
        raw=root/rid;h=sha(raw/'episode.npz');files=['manifest.json','signed_rest_behavior.json','terminal_rest_support.json','landing_boundaries.json','target_release_support_ledger.json','episode.verify.json'];m,s,t,b,l,v=(read(raw/f) for f in files);idx=m['target'];assert h==m['recording_sha256']==s['source_sha256']==t['source_sha256']==v['sha256'] and v['bit_exact_all'] and l['target_index']==idx
        assert s['original_receipts_unchanged'] and s['signed_static_support'] and s['behavior_success'] and all(s['required_non_support_conditions'].values());phase={x['entering']:x for x in b['rows']};assert {tuple(pair) for pair in phase['release']['jaw_contacts_of_target']}=={(4,idx+1),(5,idx+1)} and all(not phase[k]['jaw_contacts_of_target'] for k in ('retract','rest','terminal_after_rest'))
        lo,hi=s['terminal_ticks'];assert [lo,hi]==[t['first_completed_tick'],t['last_completed_tick']];ticks=[x for x in l['rows'] if lo<=x['tick']<=hi];assert [x['tick'] for x in ticks]==list(range(lo,hi+1)) and len(ticks)==500 and all(x['phase']=='rest' for x in ticks);forces=[]
        for x in ticks:
            vals=x['vertical_impulses_Ns'];forces.append(vals['static']/.002);assert all(abs(i)<1e-12 for key,i in vals.items() if key!='static')
        np.testing.assert_allclose(forces,t['target_weight_N'],rtol=1e-7,atol=1e-12);rows.append(dict(id=rid,sha256=h,target=idx,release_links=[4,5],jaw_clear_phases=['retract','rest','terminal_after_rest'],terminal_ticks=[lo,hi],terminal_static_fraction=float(np.mean(forces)/t['target_weight_N']),nonstatic_vertical_force_zero=True,original_endpoint_overlap=s.get('original_endpoint_overlap'),original_100ms_flags=v['flagged_100ms_gt_1uJ'],original_system_ok=v['energy_whole']['system_ok'],original_part_part_ok=v['energy_whole']['part_part_ok'],source_digests={f:sha(raw/f) for f in files},energy_cause_not_inferred=True))
    write(a.out,dict(scope='physical endpoint mapping, not a new energy grade or training admission',rows=rows));print([(r['id'],len(r['original_100ms_flags'])) for r in rows])
if __name__=='__main__':main()
