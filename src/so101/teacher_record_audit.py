"""Read-only tape analysis/publication for the stopped actual rectangular teacher task.

No physics import, dynamics, teacher actions, grade edits or admission changes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np

UNITS = 'N as reported by native jaw_loads; unvalidated solver impulse/dt estimates, not calibrated tactile sensors'


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def samples(rows):
    """Keep every sample, including zeros and extrema, in recorded order."""
    return [dict(tick=p['tick'], time_s=p['tick'] * row['dt_s'],
                 decision_id=row['decision_id'], transition_index=row['index'],
                 jaw_0_n=p['jaw_loads_n'][0], jaw_1_n=p['jaw_loads_n'][1])
            for row in rows for p in row['diagnostics']['tick_evidence']]


def distribution(trace):
    result = {'samples': len(trace), 'start_tick': trace[0]['tick'],
              'end_tick': trace[-1]['tick'], 'start_time_s': trace[0]['time_s'],
              'end_time_s': trace[-1]['time_s'], 'jaws': []}
    for jaw in range(2):
        values = np.array([s[f'jaw_{jaw}_n'] for s in trace], dtype=float)
        peak = trace[int(np.argmax(values))]
        quantiles = np.quantile(values, [0, .01, .05, .25, .5, .75, .95, .99, 1])
        result['jaws'].append(dict(jaw_index=jaw, min_n=float(values.min()),
            mean_n=float(values.mean()), std_population_n=float(values.std()),
            max_n=float(values.max()), zero_samples=int(np.count_nonzero(values == 0)),
            quantiles_n=dict(zip(['p0','p1','p5','p25','p50','p75','p95','p99','p100'], map(float, quantiles))),
            first_peak=dict(tick=peak['tick'], time_s=peak['time_s'], decision_id=peak['decision_id'],
                            transition_index=peak['transition_index']),
            equal_max_samples=int(np.count_nonzero(values == values.max()))))
    return result


def force_summary(trace):
    windows = {'entire_record': trace, 'task_after_preparation': [s for s in trace if s['decision_id'] > 1]}
    for name, decision in [('failed_probe_017',17), ('regrasp_close_020',20),
                           ('actual_constant_hold_023',23), ('lateral_transport_024',24)]:
        windows[name] = [s for s in trace if s['decision_id'] == decision]
    return dict(schema='actual-teacher-raw-jaw-load-distributions-v1', units=UNITS,
        source='full-actual-frames.jsonl diagnostics.tick_evidence.jaw_loads_n',
        filtering='NONE: all samples including zeros, signs and extrema retained; linear quantiles',
        force_validation=False, original_grades_changed=False,
        post_transport_settlement_measured=False,
        windows={name: distribution(values) for name, values in windows.items()},
        per_decision={str(d): distribution([s for s in trace if s['decision_id']==d]) for d in range(1,25)})


def save(root, name, value):
    (root/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    (root/name).chmod(0o644)


def publish(root: Path):
    rows = [json.loads(line) for line in (root/'full-actual-frames.jsonl').read_text().splitlines()]
    trace = samples(rows)
    assert len(rows)==163 and [s['tick'] for s in trace]==list(range(1,32601))
    scene=json.loads((root/'scene.json').read_text())
    episode=json.loads((root/'episode-teacher.json').read_text())
    events=[json.loads(line) for line in (root/'teacher-events.jsonl').read_text().splitlines()]
    assert events[-1]['status']=='stopped_at_assigned_task_budget' and not events[-1]['executed']
    summary=force_summary(trace)
    trace_path=root/'raw-jaw-loads.csv'
    with trace_path.open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(trace[0]));writer.writeheader();writer.writerows(trace)
    trace_path.chmod(0o644)
    summary['raw_trace']={'path':trace_path.name,'sha256':digest(trace_path)}
    summary['source_tape_sha256']=digest(root/'full-actual-frames.jsonl')
    save(root,'raw-jaw-load-distributions.json',summary)
    observations=[]
    for index in range(25):
        views=['wrist','side-contact']+(['overview'] if index in [0,23,24] else [])
        images={v:{'path':f'observation-{index:03d}-{v}.png',
                   'sha256':digest(root/f'observation-{index:03d}-{v}.png')} for v in views}
        observations.append(dict(observation_id=f'observation-{index:03d}',images=images,
            inspection_basis='Actual image openings by the LM teacher during collection; historical session attestation, not inferred from file existence'))
    decisions=[json.loads((root/f'decision-{i:03d}/decision.json').read_text()) for i in range(1,25)]
    audit=dict(schema='actual-teacher-inspection-audit-v1', observation_count=25,
        initial_images_before_any_motion=True, observations=observations,
        rendered_image_existence_alone_is_not_inspection_proof=True,
        initial_side_occluded=True, review_only_camera_corrected_after_initial_inspection=True,
        pixel_skill_decisions=[d['decision_id'] for d in decisions if d['skill']=='camera_pixel'],
        review_camera='Actual 640x480 software EGL raster RGB/depth; not photoreal training RGB',
        intended_training_camera='Separately declared actual wrist320x240; requires explicit live-render revision, no resizing/retagging',
        failed_probe_preserved=17, explicit_regrasp=[18,19,20,21],
        final_three_views_inspected=True, post_transport_settlement_measured=False)
    save(root,'teacher-observation-audit.json',audit)
    slides=['<!doctype html><meta charset="utf-8"><title>Actual teacher 004 observations</title>',
        '<style>body{font:16px sans-serif;background:#181818;color:#eee;margin:24px} img{width:min(46vw,640px);height:auto} section{border-top:1px solid #888;padding:16px 0} a{color:#8cf}</style>',
        '<h1>Actual teacher 004 — original review observations</h1>',
        '<p>25 inspected checkpoints, wrist + side; overview additionally 000/023/024. Images below reference original 640×480 review files; browser display scaling only. No training image conversion.</p>',
        '<p>Failed probe017 and regrasp preserved. Actual023 constant hold passed;024 is the single transport. Post-transport settlement was not measured. Initial000 side was occluded and prompted a review-camera change.</p>']
    for i, observation in enumerate(observations):
        reason='Initial images, tick0 before native motion.' if i==0 else decisions[i-1]['public_reason']
        slides.append(f'<section id="observation-{i:03d}"><h2>Observation {i:03d}</h2><p>{html.escape(reason)}</p>')
        for view,image in observation['images'].items():
            slides.append(f'<a href="{image["path"]}"><img loading="lazy" src="{image["path"]}" alt="{i:03d} {view}"></a>')
        slides.append('</section>')
    (root/'observation-slideshow.html').write_text('\n'.join(slides)+'\n')
    (root/'observation-slideshow.html').chmod(0o644)
    manifest=dict(schema='actual-lm-camera-teacher-rectangular-task-manifest-v1',
        family_id=scene['family_id'], frozen_family_split=scene['frozen_family_split'], source_part_id='3001',
        collection_method='Actual LM camera inspection followed by individually chosen bounded skills; not scripted trajectory collection',
        executed_teacher_decisions=24, unique_transitions=163, native_ticks=32600, native_motor_seconds=16.3,
        rejected_requests=0, failed_probe_decision=17, constant_hold_decision=23, lateral_transport_decision=24,
        teacher_declared_success=False, admitted=False, benchmark_only=True, original_grades_changed=False,
        post_transport_settlement_measured=False, physics=episode['physics'],
        lineage=dict(initial_scene_wrapper_commit='1e3a5c9', actual_motor_wrapper_commit='db45149',
            explanation='Original scene construction pin retained; authoritative per-decision source_sha256 identifies motor wrapper',
            per_decision_source_sha256={str(d['decision_id']):d['source_sha256'] for d in decisions}),
        scope='Limited HOLD evidence only; generic unsupported lift/full-task fails for unavailable validated force evidence. Raw loads are unvalidated estimates.',
        training_camera_adaptation_pending=True,
        artifacts={})
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name!='manifest-teacher-rectangular-004.json':
            manifest['artifacts'][str(path.relative_to(root))]={'sha256':digest(path),'bytes':path.stat().st_size}
    save(root,'manifest-teacher-rectangular-004.json',manifest)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    args=parser.parse_args();summary=publish(args.root)
    print(json.dumps(summary['windows'],indent=2))


if __name__=='__main__':main()
