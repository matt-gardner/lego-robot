"""Read-only summary of ONE nativePGS path per packet. NO solver/chart imports,
no prefix solves, outcome search, new trajectory or algorithm selection.
"""
import argparse
import json
from pathlib import Path

CHECKPOINTS=(0,1,2,4,8,16,32,64,128,192,256)


def summarize(path):
    report=json.loads(path.read_text())
    assert report['chart_calls']==report['prefixes_tested_with_chart']==report['world_steps']==0
    points=report['points'];rows=[]
    for p in points:
        if p['sweep'] not in CHECKPOINTS and p['sweep']!=report['original_native_sweeps']:continue
        actual=[r for r in p['rows'] if not r['speculative']]
        ranked=sorted(actual,key=lambda r:-(r['coulomb_utilization'] or 0))
        candidate=ranked[0] if ranked else None
        rows.append(dict(sweep=p['sweep'],remaining=256-p['sweep'],native_update=p['native_sweep_update_norm'],
            original_map=p['original_map_norm'],cone=p['original_cone_excess'],
            max_normal_slack=max(abs(r['normal_slack_mm_s']) for r in p['rows']),
            max_actual_torsion=max([abs(r['torsion_velocity_rad_s']) for r in actual]+[0]),
            ranked_current_coulomb=[r['coulomb_utilization'] for r in ranked],
            candidate_slip_speed=candidate['tangential_speed_mm_s'] if candidate else None,
            candidate_tangent_opposition=candidate['tangent_opposition_cosine'] if candidate else None,
            candidate_slip_vector=candidate['tangential_velocity_mm_s'] if candidate else None,
            min_tangent_dissipation=min([r['tangent_dissipation_sign_product'] for r in actual]+[0]),
            min_rolling_dissipation=min([r['rolling_dissipation_sign_product'] for r in actual]+[0]),
            min_torsion_dissipation=min([r['torsion_dissipation_sign_product'] for r in actual]+[0])))
    return dict(source=str(path),sweeps=report['original_native_sweeps'],
        native_update_stop_met=report['native_update_stop_met'],
        final_original_map=points[-1]['original_map_norm'],max_affine_drift=report['maximum_affine_free_velocity_drift'],
        diagnostic_map_evaluations=report['diagnostic_map_observations'],
        observation_overhead_not_a_free_hybrid_budget=True,chart_calls=0,world_steps=0,checkpoints=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result={path.name.removesuffix('-trace.json'):summarize(path) for path in sorted(a.folder.glob('*-trace.json'))}
    assert len(result)==13
    a.output.write_text(json.dumps(dict(cases=result,chart_prefixes_solved=0,hybrid_algorithm_selected=False),indent=2)+'\n')
    for name,value in result.items():
        print(name,'sweeps',value['sweeps'],'final_map',value['final_original_map'],'affine_drift',value['max_affine_drift'])
        if name.startswith('analytic') or name=='symmetric_noop':continue
        for row in value['checkpoints']:
            print(' ',row['sweep'],'remain',row['remaining'],'map',format(row['original_map'],'.6g'),
                  'Nslack',format(row['max_normal_slack'],'.6g'),'twist',format(row['max_actual_torsion'],'.6g'),
                  'u',[round(x,4) if x is not None else None for x in row['ranked_current_coulomb']],
                  'slip',format(row['candidate_slip_speed'],'.6g') if row['candidate_slip_speed'] is not None else None,
                  'opp',format(row['candidate_tangent_opposition'],'.6g') if row['candidate_tangent_opposition'] is not None else None,
                  'vt',row['candidate_slip_vector'])
