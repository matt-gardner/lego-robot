"""Read-only end-to-end funnel. All consecutive launched private-pick PLACE attempts stay in denominator."""
import json,sys
from pathlib import Path
BASE_IDS=tuple((s,t) for s,t in [(1890,147),(1891,114),(1892,105),(1893,34),(1894,114),(1895,109),(1896,89),(1897,105),(1898,56),(1899,93)])
# At registration only s1900 was underway. Do not select by receipt presence or outcome.
CUT='2026-12-19T20:32:02+00:00'
def report(root):
    p=json.loads((root/'progress.json').read_text());status={r['id']:r for r in p['attempt_manifests']};rows=[]
    for f in root.glob('I*/manifest.json'):
        m=json.loads(f.read_text());d=f.parent
        if m.get('collection_intent')!='place' or (not (d/'acquisition').is_dir() and m.get('status')!='unbound_no_checked_route'):continue
        r=status.get(d.name,{});rows.append(dict(seed=m['seed'],target=m['target'],id=d.name,started=m['started'],status=m['status'],outcome=m.get('held_outcome'),guard=m.get('result',{}).get('place_guard_abort'),behavior=bool(r.get('behavior_success')),grounded_success=bool(r.get('grounded_behavior_success')),image_done=(d/'images.json').is_file(),check_done=(d/'check.json').is_file(),pickup_plan=(d/'acquisition/pickup_path.json').is_file()))
        read=lambda f:json.loads(f.read_text()) if f.is_file() else {}
        path=read(d/'acquisition/pickup_path.json');acq=read(d/'acquisition/manifest.json');res=acq.get('result',{})
        rows[-1].update(selection_policy=m.get('selection_policy',acq.get('selection_policy')),selection_id=m.get('selection_id',acq.get('selection_id')))
        routed=read(d/'acquisition/settled_pickup_route.json');rows[-1].update(settled_route_decision=routed.get('decision'),settled_selection_wall_s=routed.get('settled_selection_wall_s'),actual_contact_ticks_by_phase=res.get('private_contact_ticks_by_phase'),measured_lift_mm=res.get('lift_mm'),private_hold_pass=res.get('grasp_pass'))
        rows[-1].update(path_check=path.get('planned_approach_check'),path_clear=path.get('clear'),private_path_planning_wall_s=path.get('private_path_planning_wall_s'),native_step_wall_s=res.get('native_step_wall_s'),recorder_wall_s_including_setup=res.get('wall_s'),simulated_duration_s=res.get('sim_s'))
    rows.sort(key=lambda r:r['started']);base=[r for r in rows if (r['seed'],r['target']) in BASE_IDS];after=[r for r in rows if r['started']>CUT][:10]
    def cohort(a):return dict(launched=len(a),confirmed=sum(r['behavior'] for r in a),grounded=sum(r['grounded_success'] for r in a),pending=sum(r['status'] in ('generating','planning_held') or (r['status']=='recorded' and not (r['image_done'] and r['check_done'])) for r in a),attempts=a)
    pre=[r for r in rows if r.get('selection_policy')=='place.exposed-route-before-binding.v1'];seen={r['selection_id'] for r in pre}
    for sf in root.glob('checkpoints/prebind-v1/*/intent.json'):
        intent=json.loads(sf.read_text());sid=intent['selection_id']
        if sid not in seen:pre.append(dict(id=sid,seed=intent['seed'],target=None,started=intent['started'],status='generating',grounded_success=False,behavior=False,selection_id=sid))
    return dict(baseline=cohort(base),next_ten=cohort(after),prebind_all=cohort(sorted(pre,key=lambda r:r['started'])))
if __name__=='__main__':print(json.dumps(report(Path(sys.argv[1])),indent=2))
