"""Summarize one attribution run; deliberately no old/new throughput comparison."""
import argparse
import json
from pathlib import Path
import statistics as stats


def summarize(data):
    assert data['status']=='completed' and len(data['steps'])==6
    assert data['controlled_identity']['sft_data_detail']
    probes=[s['sft_data_probe'] for s in data['steps'][1:]]
    names=sorted({n for p in probes for n in p['stages']})
    stages={n:dict(calls_per_update=stats.mean(p['stages'].get(n,{}).get('calls',0) for p in probes),
        inclusive_ms_per_update=1000*stats.mean(p['stages'].get(n,{}).get('inclusive_s',0.) for p in probes)) for n in names}
    for name in stages:
        inclusive=stages[name]['inclusive_ms_per_update']
        children=1000*stats.mean(sum(e['wall_s'] for e in p['events'] if e['parent']==name) for p in probes)
        stages[name]['exclusive_residual_ms_per_update']=inclusive-children
    render={k:1000*stats.mean(p['render_record_s'][k] for p in probes) for k in probes[0]['render_record_s']}
    rows=[r for e in data['episodes'] for r in e['transitions']]
    assert len(rows)==24
    for row in rows:
        assert len(row['native_profile_delta_s'])==7
        assert [row['native_stage_delta_s'][name] for name in data['native_stage_names']]==row['native_profile_delta_s']
    actual_profile={key.removesuffix('_seconds')+'_ms':1000*stats.mean(s['input_profile'][key] for s in data['steps'][1:])
                    for key in data['steps'][0]['input_profile'] if key.endswith('seconds')}
    actual_profile['forward_boundary_hash_ms']=1000*stats.mean(s['input_boundary']['forward_boundary_hash_seconds'] for s in data['steps'][1:])
    labels=[e for e in data['host_events'] if e['stage']=='GL_context_and_offscreen_FBO_restore_and_labels' and e['barrier']>2]
    return dict(scope='One diagnostic, five post-first-update B4 batches. Nested host attribution only; NOT an optimization or causal throughput comparison.',
        data_total_mean_ms=1000*stats.mean(e['wall_s'] for e in data['host_events']
                   if e['stage']=='SFT_B4_data_fresh_renders_and_collate' and e['barrier']>2),
        per_update_request_counts=[{k:s['sft_data_probe'][k] for k in
                  ('image_requests','fresh_unique_images','coalesced_requests')} for s in data['steps']],
        stages=stages, render_record_ms_per_update=render,
        new_probe_bookkeeping_mean_ms=1000*stats.mean(p['observer_bookkeeping_s'] for p in probes),
        startup_wrapper_calibration=data['sft_probe_wrapper_calibration'],
        existing_supervised_input_profile_ms=actual_profile,
        GL_calls_during_SFT_data=sum(p['GL_label_calls']+p['GL_segmentation_calls'] for p in probes),
        main_control_GL_segmentation_calls=len(labels),
        main_control_GL_segmentation_inclusive_ms=1000*sum(e['wall_s'] for e in labels),
        native_stage_persistence_all_24_transitions_exact=True,
        native_stage_wall_mean_ms={name:1000*stats.mean(row['native_stage_delta_s'][name] for row in rows) for name in data['native_stage_names']},
        reset_proofs=[e['reset_parity'] for e in data['episodes']],
        memory=data['memory'], cpu_rss_after_training_bytes=data['cpu_rss_after_training_bytes'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=summarize(json.loads(args.input.read_text()))
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
