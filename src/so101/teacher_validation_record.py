"""Finalize the STOPPED actual005 VAL recording; no actions/dynamics/derivatives.

New actual record only. Does not mutate inventory001 or wrist candidate002.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from so101.rust_demonstrations import canonical, digest, grade_episode, validate_transition, write_new
from so101.teacher_record_audit import distribution, samples, UNITS

FAMILY='69254ee3776b15ac0a6ac08f3d236c2a1b91f6378334700ed0ea24170098b021'


def load(path):return json.loads(Path(path).read_text())
def tape(path):return [json.loads(line) for line in Path(path).read_text().splitlines()]
def ref(root,path):return dict(path=str(path.relative_to(root)),sha256=digest(path))


def finalize(root):
    root=Path(root)
    if (root/'manifest-teacher-validation-005.json').exists():raise FileExistsError('Actual005 already finalized; no overwrite')
    scene=load(root/'scene.json');freeze=load(root/'family-freeze.json');stop=load(root/'terminal-stop.json')
    if scene['family_id']!=FAMILY or freeze['family_id']!=FAMILY or freeze['frozen_family_split']!='validation':
        raise ValueError('Frozen actual005 family/split mismatch')
    if freeze['independent_seed']!=25 or scene['physics']['native_sha256']!='a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177':
        raise ValueError('Actual005 source pin mismatch')
    events=tape(root/'teacher-events.jsonl');completed=[e for e in events if e['status']=='completed']
    if len(completed)!=19 or completed[-1]['tick']!=26200 or stop['no_more_motor_actions'] is not True:
        raise ValueError('Expected stopped nineteen-decision actual task')
    rows=[]
    for event in completed:
        for local in tape(root/event['frames']):
            row=dict(local,index=len(rows),decision_id=event['decision_id'],source_local_index=local['index'])
            validate_transition(row,scene['mapping'],rows[-1]['post'] if rows else None)
            rows.append(row)
    if len(rows)!=131 or rows[-1]['post']['tick']!=26200:raise ValueError('Incomplete actual tape')
    # Journal stop so the ordinary camera-teacher loader refuses further actions.
    terminal=dict(event_id='terminal',status=stop['status'],executed=False,tick=26200,time_s=13.1,
        reason='Assigned actual corrected-HOLD task finished after final wrist/side/overview inspection; no further motor actions')
    if len(events)==19:
        with (root/'teacher-events.jsonl').open('a') as stream:stream.write(canonical(terminal)+'\n')
    elif events[-1]!=terminal:raise ValueError('Unexpected terminal/rejected event')
    frames=root/'full-actual-frames.jsonl'
    with frames.open('x') as stream:
        for row in rows:stream.write(canonical(row)+'\n')
    episode=dict(schema='actual-lm-corrected-hold-validation-episode-v1',episode_id='lm-camera-teacher-corrected-validation-005',
        family_id=FAMILY,frozen_family_split='validation',independent_seed=25,source_part_id='3005',
        family_freeze=ref(root,root/'family-freeze.json'),mapping=scene['mapping'],physics=scene['physics'],
        scene=dict(xml_path=scene['scene_xml_path'],xml_sha256=scene['scene_xml_sha256'],assets=scene['scene_assets']),
        initial_state=scene['initial_state'],initial_snapshot=scene['initial_snapshot'],
        task=dict(kind='grasp_test_lift_hold',target_body_name=scene['target_body_name'],target_body_id=scene['target_body_id'],
            scope='One genuine new-family VAL camera-driven task; grip, final actual corrected HOLD and generic lift/full-force evaluated separately'),
        grading_evidence='native-tick-v1',grading_rules=dict(required_hold_s=1.,min_jaw_load_n=1e-5,
            max_relative_speed_m_s=.03,max_slip_m=.001,max_overlap_m=.001,max_static_overlap_m=.0003,min_lift_m=.01),
        settlement=completed[0]['settlement'],settlement_scope='Actual preparation hold001, not final scene observer',
        task_start_checkpoint=dict(decision_id=1,snapshot=completed[0]['snapshot'],sha256=completed[0]['snapshot_sha256']),
        all_actual_transitions=131,preparation_transitions=15,graded_task_transitions=116,executed_teacher_decisions=19,
        rejected_motor_requests=0,regrasps_executed=0,diagnostic_lift_decision=17,additional_lift_decision=18,constant_hold_decision=19,
        full_actual_frames=ref(root,frames),teacher_declared_success=False,benchmark_only=True,admitted=False)
    write_new(root/'episode-teacher.json',episode)
    task_rows=[r for r in rows if r['decision_id']>1]
    hold_episode={**episode,'task':{**episode['task'],'kind':'grasp_window'}}
    lift_episode={**episode,'task':{**episode['task'],'kind':'lift'}}
    hold=grade_episode(hold_episode,task_rows);lift=grade_episode(lift_episode,task_rows)
    actual_hold=[r for r in rows if r['decision_id']==19]
    prior=[r for r in rows if r['decision_id']==18][-1]['action']['joint_targets_rad']
    points=[p for r in actual_hold for p in r['diagnostics']['tick_evidence']]
    exact_intervals=all(r['action']['joint_targets_rad']==prior for r in actual_hold)
    exact_ticks=all(p['native_command_input_rad']==prior for p in points)
    if not exact_intervals or not exact_ticks or len(points)!=2400:raise ValueError('Actual HOLD target constancy failed')
    observer=completed[-1]['settlement']
    proof=dict(schema='actual-teacher-constant-hold-proof-v1',decision_id=19,
        source='ACTUAL recorded teacher HOLD, not a counterfactual or scripted episode',
        six_targets_rad=prior,all_interval_targets_exact=exact_intervals,all_native_tick_inputs_exact=exact_ticks,
        native_ticks=2400,start_tick=23800,end_tick=26200,observer=observer,
        prior_command_from_decision=18,producer_fix_commit='c255956',
        recorded_hold_frames=ref(root,root/'decision-019/frames.jsonl'),admitted=False)
    write_new(root/'actual-constant-hold-proof.json',proof)
    trace=samples(rows)
    if [p['tick'] for p in trace]!=list(range(1,26201)):raise ValueError('Incomplete raw load tick population')
    path=root/'raw-jaw-loads.csv'
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(trace[0]));writer.writeheader();writer.writerows(trace)
    named={'entire_record':trace,'task_after_preparation':[p for p in trace if p['decision_id']>1]}
    for name,decision in [('closure016',16),('diagnostic_lift017',17),('additional_lift018',18),('actual_constant_hold019',19)]:
        named[name]=[p for p in trace if p['decision_id']==decision]
    forces=dict(schema='actual-teacher-raw-jaw-load-distributions-v1',units=UNITS,
        filtering='NONE: preserve all samples including zeros/extrema/signs; linear quantiles',
        source_tape=ref(root,frames),raw_trace=ref(root,path),force_validation=False,original_grades_changed=False,
        windows={name:distribution(values) for name,values in named.items()},
        per_decision={str(d):distribution([p for p in trace if p['decision_id']==d]) for d in range(1,20)})
    write_new(root/'raw-jaw-load-distributions.json',forces)
    qualification=dict(schema='actual-lm-corrected-hold-validation-outcomes-v1',family_id=FAMILY,
        frozen_family_split='validation',source_part_id='3005',hold_scope=hold,lift_scope=lift,
        grade_population=dict(source_indices_half_open=[15,131],task_transitions=116,preparation_rows_retained=15),
        grade_projections=dict(hold='Pinned pure grader on explicit grasp_window projection of original task; only numerical grip/HOLD scope',
            lift='Pinned pure grader on explicit lift projection; force/full-task fail-closed'),
        independent_grader_sha256=digest(Path(__file__).with_name('rust_demonstrations.py')),
        actual_final_constant_hold_observer=observer,actual_hold_all6targets_constant_every_tick=exact_ticks,
        actual_hold_native_ticks=2400,executed_teacher_decisions=19,all_actual_transitions=131,
        preparation_transitions=15,graded_task_transitions=116,rejected_motor_requests=0,regrasps_executed=0,
        diagnostic_lift_followed_visual_attestation=True,additional_lift_followed_visual_attestation=True,
        native_start_tick=0,native_end_tick=26200,motor_time_s=13.1,
        raw_jaw_load_peak_n=[j['max_n'] for j in forces['windows']['entire_record']['jaws']],
        full_task_success=False,teacher_declared_success=False,admitted=False,
        existing_inventory_or_wrist_derivatives_modified=False,readiness_promoted=False)
    write_new(root/'qualification-teacher.json',qualification)
    decisions=[load(root/f'decision-{i:03d}/decision.json') for i in range(1,20)]
    observations=[]
    for i in range(20):
        views=['wrist','side-contact']+(['overview'] if i in (0,19) else [])
        observations.append(dict(observation_id=f'observation-{i:03d}',
            images={v:ref(root,root/f'observation-{i:03d}-{v}.png') for v in views}))
    audit=dict(schema='actual-teacher-inspection-audit-v1',basis='Historical session actual image openings by the LM, not inferred from image existence',
        initial_images_before_any_motion=True,observation_count=20,observations=observations,
        pixel_skill_decisions=[d['decision_id'] for d in decisions if d['skill']=='camera_pixel'],
        overview_actually_opened_at=[0,19],review_size=[640,480],intended_training_size=[320,240],
        review_not_training_rgb=True,initial_review_io_collision_preserved=ref(root,root/'initial-side-render-name-collision.json'),
        rejected_motor_requests=0,terminal_stop=ref(root,root/'terminal-stop.json'))
    write_new(root/'teacher-observation-audit.json',audit)
    # Compact original-image review, no new raster or photoreal training images.
    html=['<!doctype html><meta charset="utf-8"><title>Actual005 review observations</title>',
        '<style>body{font:16px sans-serif}img{width:min(46vw,640px);height:auto}section{border-top:1px solid #888}</style>',
        '<h1>Actual005: original640 review only, no training-RGB conversion</h1>',
        '<p>20 inspected wrist+side checkpoints; overview additionally000/019. Tick0 naming collision preserved. No regrasp, release or transport.</p>']
    for item in observations:
        html.append('<section><h2>'+item['observation_id']+'</h2>')
        html.extend('<img loading="lazy" src="'+image['path']+'">' for image in item['images'].values());html.append('</section>')
    slideshow=root/'observation-slideshow.html';slideshow.write_text('\n'.join(html)+'\n')
    for p in root.rglob('*'):
        if p.is_file():p.chmod(0o644)
        elif p.is_dir():p.chmod(0o755)
    root.chmod(0o755)
    manifest=dict(schema='actual-lm-corrected-hold-validation-manifest-v1',family_id=FAMILY,frozen_family_split='validation',independent_seed=25,
        source_part_id='3005',collection_method='Actual LM camera inspection and individually selected bounded skills, not scripted trajectory or hidden-pose grasp targeting',
        benchmark_only=True,admitted=False,teacher_declared_success=False,readiness_promoted=False,
        executed_teacher_decisions=19,unique_actual_transitions=131,native_ticks=26200,motor_time_s=13.1,
        rejected_motor_requests=0,regrasps_executed=0,initial_nonmotor_review_IO_failure_preserved=True,
        finalizer_source_sha256=digest(__file__),recording_wrapper_source_sha256=decisions[0]['source_sha256'],
        actual_constant_hold_decision_id=19,no_more_motor_actions=True,
        existing_inventory001_and_candidate002_unchanged=True,derivative_expansion_not_performed=True,
        artifacts={str(p.relative_to(root)):dict(sha256=digest(p),bytes=p.stat().st_size) for p in sorted(root.rglob('*')) if p.is_file()})
    write_new(root/'manifest-teacher-validation-005.json',manifest)
    return qualification


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);args=parser.parse_args()
    print(json.dumps(finalize(args.root),indent=2))


if __name__=='__main__':main()
