"""Summarize one render-only attribution, without an optimization speedup claim."""
import argparse
import json
from pathlib import Path


def summarize(data):
    assert data['status']=='completed' and data['optimizer_updates']==data['native_steps']==0
    assert len(data['warmups'])==3 and len(data['passes'])==2
    for record in data['passes']:
        assert len(record['renders'])==10 and len(record['requests'])==16
        assert sum(r['reused_in_batch'] for r in record['requests'])==6
    detail=data['passes'][1]
    assert detail['AST_proof']['stripped_instrumented_AST_exact']
    probe=detail['scene_update_probe']
    counts=probe['counts']
    cpu=data['preflight']['counts']
    assert counts['visible_geom_visits']==sum(r['visible_geoms'] for r in cpu)
    assert counts['changed_pose_geoms']==sum(r['changed_geoms'] for r in cpu)
    assert counts['unchanged_pose_geoms']==sum(r['unchanged_geoms'] for r in cpu)
    assert counts['parameters_update_calls']==10
    stages={name:dict(calls=v['calls'],total_ms=1000*v['inclusive_s']) for name,v in probe['stages'].items()}
    metadata=probe['stages']['python_static_name_material_prefix']['inclusive_s']
    criteria=data['preflight']['materiality_predeclared']
    threshold=criteria['minimum_static_metadata_cost_s']
    result=dict(scope='One render-only diagnostic on exact last-B4 requests, not training, optimization or causal whole-wall speedup.',
        zero_optimizer_and_native_steps=True,actual_fresh_images=23,
        stages=stages,counts=counts,CPU_count_matches_actual_geometry_visits=True,
        observer_bookkeeping_ms=1000*probe['observer_bookkeeping_s'],
        observer_scope='Partial measured stack/counter/event work only; context dispatch, proxy and clock perturbation not fully isolated. No speedup inferred from baseline/instrumented wall difference.',
        materiality=dict(predeclared=criteria,static_metadata_measured_ms=1000*metadata,
            fraction_of_full_B4_update_percent=100*metadata/criteria['reference_mean_full_B4_update_s'],
            passes_predeclared_gate=metadata>=threshold,metadata_cache_implemented=False),
        fresh_output_pairs=dict(bitexact_pairs=sum(r['fresh_pair_comparison']['bitexact'] for r in detail['renders']),
            total_pairs=10,changed_channels_total=sum(r['fresh_pair_comparison']['changed_channels'] for r in detail['renders']),
            max_changed_channels_in_pair=max(r['fresh_pair_comparison']['changed_channels'] for r in detail['renders']),
            max_abs_uint8=max(r['fresh_pair_comparison']['max_abs_uint8'] for r in detail['renders']),
            criterion='Report every mismatch. No tolerance relaxation or renderer optimization accepted.'),
        passes=[dict(name=record['name'],original_render_total_ms=1000*sum(r['render_wall_s'] for r in record['renders']),
            recorded_component_ms={name.removesuffix('_seconds')+'_ms':1000*sum(r['timings'][name] for r in record['renders']) for name in record['renders'][0]['timings']}) for record in data['passes']],
        limits='parameters.update includes notifications/JIT/evaluation/geometry acceleration work. Extra post-update sync measures pending current-thread work, not isolated BVH kernels; do not sum nested timings.')
    if data.get('backend_detail'):result['backend_internal']=summarize_backend(data)
    return result


def summarize_backend(data):
    record=data['passes'][1]
    assert record['backend_AST_proof']['stripped_instrumented_AST_exact']
    before=data['preflight']['backend']['identities']
    assert data['backend_identities_after']==before
    probe=record['backend_update_probe']
    stages=probe['stages']
    api=record['scene_update_probe']['stages']['mitsuba_parameters_update']['inclusive_s']
    callbacks={name.removeprefix('callback:'):value for name,value in stages.items() if name.startswith('callback:')}
    direct=sum(value['inclusive_s'] for value in callbacks.values())
    count=sum(value['calls'] for value in callbacks.values())
    assert count==sum(probe['node_kind_counts'].values())
    return dict(pinned_identities_unchanged=True,identities=before,
        API_total_ms=1000*api,
        stages={name:dict(calls=v['calls'],total_ms=1000*v['inclusive_s']) for name,v in stages.items()},
        candidate_key_visits=probe['counts'].get('candidate_key_visits',0),
        scheduled_key_visits=probe['counts'].get('scheduled_key_visits',0),
        callback_count=count,node_kind_counts=probe['node_kind_counts'],
        disjoint_direct_callback_total_ms=1000*direct,
        direct_callback_fraction=direct/api,
        notify_loop_including_callbacks_ms=1000*stages['notify_nodes_bottom_up']['inclusive_s'],
        hypothesis=data['preflight']['backend']['hypothesis_predeclared'],
        hypothesis_supported=direct/api>=data['preflight']['backend']['callback_dominance_threshold_fraction'],
        backend_partial_bookkeeping_ms=1000*probe['observer_bookkeeping_s'],
        outer_partial_bookkeeping_ms=1000*record['scene_update_probe']['observer_bookkeeping_s'],
        source_AST_and_class_private_names_preserved=True,
        limits='Sum direct callback types only once; notification loop already contains all callbacks. These are opaque ordered CPU/API boundaries, not exclusive node GPU or BVH kernel times.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=summarize(json.loads(args.input.read_text()))
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
