"""Join the split-audited candidate rows to original source decisions/diagnostics; no grading or replay."""
import argparse
from collections import Counter
from pathlib import Path
from so101.control_model.dense_tape import read, write, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('split_audit','inventory','old_use','out'): p.add_argument(key,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    audit=read(a.split_audit); inventory={r['id']:r for r in read(a.inventory)};old=read(a.old_use);rows=[];counts=Counter()
    assert audit['input_sha256'][str(a.inventory)]==sha(a.inventory)
    for item in audit['records']:
        rid=item['id'];r=inventory[rid];d=Path(r['packet']);m=read(d/'manifest.json');vpath=d/'episode.verify.json';v=read(vpath) if vpath.exists() else {}
        assert item['recording_sha256']==sha(d/'episode.npz')==r['recording_sha256'];historical=old['recordings'].get(rid)
        assert historical is None or historical==item['recording_sha256'];assert bool(historical)==item['from_historical_five']
        if v and v.get('sha256')!=item['recording_sha256']:raise ValueError(f'{rid} verifier hash mismatch')
        energy=v.get('energy_whole',{}); review=r.get('review_only') is True or r.get('catalog_status')=='review_only';status='historical_exact_scope' if historical else 'new_candidate_no_use_decision_in_this_report'
        counts[status]+=1;counts['review_designation']+=int(review);counts['bound_verify']+=bool(v);counts['bit_exact_true']+=v.get('bit_exact_all') is True
        for k in ('static_ok','system_ok','part_part_ok'):
            counts[f'{k}:{energy.get(k)}']+=1
        rows.append(dict(**item,scope_status=status,source_manifest_sha256=sha(d/'manifest.json'),original_verify_path=str(vpath) if v else None,original_verify_sha256=sha(vpath) if v else None,
                         original_catalog_records=r['source_catalog_rows'],original_manifest_training_admission=m.get('training_admission'),historical_current=r['current'],original_success=r['original_success'],strict_behavior=r['strict_behavior'],source_status=m.get('status'),catalog_status=r.get('catalog_status'),review_only_field=r.get('review_only'),review_designation=review,
                         original_bit_exact=v.get('bit_exact_all'),original_energy_whole=energy if v else None,original_command_excess_uJ=v.get('command_window_excess_uJ'),original_flagged_bins=v.get('flagged_100ms_gt_1uJ'),original_supplemental=r.get('supplemental')))
    write(a.out/'evidence.json',dict(schema='candidate-original-evidence-v1',status='not a new admission, exception, waiver or rejection',split_audit_sha256=sha(a.split_audit),inventory_sha256=sha(a.inventory),historical_training_use_sha256=sha(a.old_use),counts=dict(counts),rows=rows));print(dict(counts))
if __name__=='__main__':main()
