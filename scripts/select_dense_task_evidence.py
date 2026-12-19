"""Select a conservative task-supported subset for consumer qualification, not an administrative admission decision."""
import argparse
from pathlib import Path
from collections import Counter
from so101.control_model.dense_tape import read,write,sha


def classify(row,raw):
    m=read(raw/'manifest.json');v=read(raw/'episode.verify.json');target=int(m.get('target_index',m.get('target')));oc=v['command_outcome'];cmd=row['command'];assert int(oc['target'])==target
    assert v['sha256']==row['recording_sha256'] and v['bit_exact_all'] and row['original_success'] and row['strict_behavior']
    en=v['energy_whole']; bad=[int(k[0]) for k in en['static_over_tol']];assert len(bad)==len(set(bad)); reasons=[]; physical={}; used=['manifest.json','episode.verify.json']
    if row['catalog_status'] in ('generation_pending','qualification_pending'): reasons.append('original source status '+row['catalog_status'])
    if m.get('training_admission') is False:reasons.append('explicit source training prohibition')
    if target in bad or target==en['worst_static_part']:reasons.append('named target explicitly in static excess ledger')
    if en['system_ok'] is not True:reasons.append('whole-system check unresolved')
    if en['part_part_ok'] is not True:reasons.append('part-pair check unresolved; not localized to incidental bodies')
    if v['flagged_100ms_gt_1uJ']:reasons.append('positive 100ms bins; task-phase attribution required')
    contact=v.get('physical_contact_check',{}).get('phase',{});jaw=raw/'jaw_contact_audit.json'
    if cmd=='view':
        vv=oc.get('view',{});physical=dict(passed=oc.get('pass'),hold_s=vv.get('hold_ticks',0)*oc.get('dt',0),arm_part_contact_ticks=oc.get('arm_part_contact_ticks'))
        ok=physical['passed'] is True and physical['hold_s']>=1 and physical['arm_part_contact_ticks']==0
    elif cmd=='push':
        physical=dict(passed=oc.get('pass'),named_contact_ticks=oc.get('arm_target_contact_ticks'),final_xy_error_mm=oc.get('final_xy_error_mm'))
        ok=physical['passed'] is True and (physical['named_contact_ticks'] or 0)>0
    else:
        physical=dict(picked=oc.get('picked'),grasp_pass=oc.get('grasp_pass'),placed=oc.get('placed'),aborted=oc.get('aborted'),task_contact_source=None)
        phases=('close','lift','hold') if cmd=='grasp' else ('close','lift'); support=False
        if all(contact.get(k,{}).get('opposed_ticks',0)>0 for k in phases):
            support=True;physical['task_contact_source']='native named opposed ticks'
        elif jaw.exists():
            j=read(jaw); used.append(jaw.name);support=j.get('target_index')==target and all(j['phases'].get(k,{}).get('both_named_jaws_in_interval',0)>0 for k in phases);physical['task_contact_source']='named opposite jaws in recorded intervals' if support else None
        ok=support and physical['picked'] is True and (physical['grasp_pass'] if cmd=='grasp' else physical['placed']) is True and not physical['aborted']
    if not ok:reasons.append('command-specific target/contact evidence incomplete')
    # Record camera data sources, not permission to use their pixels in the trainer.
    candidates=['wrist.png.zip','wrist.mp4','public/inputs.npz','inputs.npz','episode.wrist_region.json','public_command.json','public/public_command.json','frozen_command_source.json','render_refs.json']
    sources=[s for s in candidates if (raw/s).is_file()];public=[]
    for key in ('public_command.json','public/public_command.json'):
        if key not in sources:continue
        c=read(raw/key);public.append(dict(path=key,source_camera=c.get('source_camera',c.get('camera')),source_timestamp=c.get('source_timestamp',c.get('source_time_s')),has_oriented_box=any('box_cxcywhr' in e for e in c.get('entities',[]))))
    return dict(id=row['id'],seed=row['seed'],command=cmd,recording_sha256=row['recording_sha256'],starts=row['eligible_starts'],historical_five=row['from_historical_five'],target=target,static_flags_target=target in bad,worst_static_part=en['worst_static_part'],reported_flagged_part_indices=bad,case_evidence=physical,source_status=row['catalog_status'],review_designation=row['review_designation'],reasons=reasons,usable_for_live_qualification=not reasons,inputs_used={s:sha(raw/s) for s in used},camera_source_files=sources,public_command_provenance=public,wrist_gold='visible-pixel surrogate available from recorded scene in current dense provider',planner_wrist_geometry='no verified per-observation causal planner stream in inspected trainer inputs; not supplied by an external tick-zero command, wrist video or simulator mask')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('evidence',type=Path);p.add_argument('inventory',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    evidence=read(a.evidence);assert evidence['inventory_sha256']==sha(a.inventory);packets={r['id']:Path(r['packet']) for r in read(a.inventory)};rows=[classify(r,packets[r['id']]) for r in evidence['rows']];selected=[r for r in rows if not r['historical_five'] and r['usable_for_live_qualification']];write(a.out/'task-decision.json',dict(schema='candidate-task-evidence-decision-v1',status='physical and task shortlist for original visible-gold contract, not production admission or planner annotations',evidence_sha256=sha(a.evidence),shortlist=[r['id'] for r in selected],rows=rows));print([r['id'] for r in selected]);print(dict(Counter(r['command'] for r in selected)),sum(r['starts'] for r in selected),'starts')
if __name__=='__main__':main()
