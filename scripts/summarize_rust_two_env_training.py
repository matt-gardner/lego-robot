"""Validate and compare ONLY the NEW two-env actorB2/SFTB4 workload."""
import argparse
import json
from pathlib import Path
import statistics as stats


def summarize(folders):
    results=[]
    identity=None
    for folder in folders:
        data=json.loads((folder/'live_input_training.json').read_text())
        receipt=json.loads((folder/'remote_status.json').read_text())
        assert data['status']=='completed' and receipt['state']=='completed' and receipt['returncode']==0
        assert len(data['steps'])==6 and len(data['barriers'])==12
        assert [len(e['transitions']) for e in data['episodes']]==[12,12]
        for e in data['episodes']:
            assert len(e['observations'])==13
            assert all(e['reset_parity'][k] for k in ('snapshot_same_build','exact_state_replay',
                         'exact_grade_replay','exact_contact_velocity_peak_replay'))
        for update_index,step in enumerate(data['steps']):
            first=2*update_index
            assert step['sample_order']==[[first,0],[first,1],[first+1,0],[first+1,1]]
            assert step['optimizer_batch']==4 and step['micro_batch']==4
            assert step['gradient_norm']>0 and step['parameter_max_abs_change']>0
            assert len(step['input_image_sha256'])==16
        assert data['barriers'][0]['inference']['actions_only_exact_parity']
        assert all(b['inference']['action_shape']==[2,50,32] for b in data['barriers'])
        if identity is None: identity=data['controlled_identity']
        assert identity==data['controlled_identity'], 'controlled source/initial/config mismatch'
        events=[e for e in data['host_events'] if e['barrier']>2]
        def stage(name):
            values=[e['wall_s'] for e in events if e['stage']==name]
            return 1000*stats.mean(values) if values else None
        steps=data['steps'][1:]
        controls=data['barriers'][2:]
        workers=data['worker_roundtrips'][2:]
        child=[v['telemetry'] for w in workers for v in w['workers'].values()]
        responses=[v['response'] for w in workers for v in w['workers'].values()]
        overlaps=[]
        for row in workers:
            intervals=[(v['telemetry']['step_start'],v['telemetry']['step_end']) for v in row['workers'].values()]
            overlaps.append(max(0.,min(b for a,b in intervals)-max(a for a,b in intervals)))
        core=(sum(b['control_seconds'] for b in controls)+sum(s['step_seconds'] for s in steps))/10
        results.append(dict(run=folder.name, dispatch=data['dispatch'],
            core_ms_per_two_env_barrier=1000*core, core_ms_per_transition=500*core,
            control_ms=1000*stats.mean(b['control_seconds'] for b in controls),
            SFT_B4_total_ms=1000*stats.mean(s['step_seconds'] for s in steps),
            actor_B2_total_ms=stage('actual_actor_B2_total'),
            actor_input_ms=stage('actor_input_history_labels_transfer_tokenize'),
            actor_sample_sync_ms=stage('actual_actor_B2_sampling_and_sync'),
            worker_barrier_ms=stage('native_worker_dispatch_barrier_total'),
            post_state_FK_labels_RGB_history_ms=stage('post_state_grade_FK_fresh_RGB_history'),
            SFT_data_render_collate_ms=stage('SFT_B4_data_fresh_renders_and_collate'),
            SFT_forward_preprocess_sync_ms=stage('actual_SFT_B4_forward_preprocess_and_sync'),
            SFT_backward_sync_ms=stage('actual_SFT_B4_backward_and_sync'),
            SFT_AdamW_sync_ms=stage('actual_SFT_B4_AdamW_and_sync'),
            child_step_mean_ms=1000*stats.mean(c['step_s'] for c in child),
            child_gather_mean_ms=1000*stats.mean(c['gather_s'] for c in child),
            child_response_encode_ms=1000*stats.mean(c['response_write']['encode_s'] for c in child),
            parent_response_decode_ms=1000*stats.mean(c['decode_s'] for c in responses),
            response_bytes_mean=stats.mean(c['bytes'] for c in responses),
            child_step_overlap_total_s=sum(overlaps),
            startup_seconds=data['startup_seconds'], managed_seconds=receipt['elapsed_seconds'],
            body_seconds=data['total_seconds'],
            reset_proof_wall_s=next(e['wall_s'] for e in data['host_events'] if e['stage']=='separate_same_build_native_reset_and_full_tape_replay_proof'),
            memory=data['memory'], cpu_rss_after_training_bytes=data['cpu_rss_after_training_bytes'],
            worker_peak_rss_bytes=[r['value']['peak_rss_bytes'] for r in data['worker_ready']],
            initial_observations=[{k:e['observations'][0][k] for k in
                ('state_id','camera_sha256','image_u8_sha256')} for e in data['episodes']],
            sampler_gpu_spans=data['sampler_gpu_spans']))
    serial=[r for r in results if r['dispatch']=='serial']
    parallel=[r for r in results if r['dispatch']=='parallel']
    assert len(serial)==len(parallel)==2
    means={mode:{key:stats.mean(r[key] for r in group) for key in
            ('core_ms_per_two_env_barrier','worker_barrier_ms','actor_B2_total_ms','SFT_B4_total_ms',
             'managed_seconds','startup_seconds','reset_proof_wall_s')}
           for mode,group in [('serial',serial),('parallel',parallel)]}
    a,b=means['serial']['core_ms_per_two_env_barrier'],means['parallel']['core_ms_per_two_env_barrier']
    return dict(scope='NEW two-env capacity workload ONLY, warmup first2 barriers/firstupdate excluded. Core=nonoverlapping control+full update; do not add nested stages. No single-env comparison or learning claim.',
        controlled_identity=identity, runs=results, means=means,
        observed_core_reduction_percent=100*(1-b/a), observed_core_speedup=a/b,
        initial_camera_state_equal=all([v['state_id'] for v in r['initial_observations']]==
            [v['state_id'] for v in results[0]['initial_observations']] and
            [v['camera_sha256'] for v in r['initial_observations']]==
            [v['camera_sha256'] for v in results[0]['initial_observations']] for r in results),
        cross_run_action_or_trajectory_equality_claim=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs=4)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=summarize(args.folders)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('controlled_identity','runs')},indent=2))
