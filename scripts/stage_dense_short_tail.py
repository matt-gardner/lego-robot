"""Resolve short unobserved action tails without manufacturing an observation or consuming a partial next label."""
import argparse
import traceback
from pathlib import Path
import numpy as np
from inventory_scripted_recordings import geometry_check
from stage_dense_preaction_candidates import stage as preaction
from stage_dense_structural_candidates import stage as structural
from so101.control_model.dense_tape import read, write, sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('robot',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.robot)=='6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176'; limits=np.array([j['range'] for j in read(a.robot)['joints']]);rows=[];ex=[]
    for r in read(a.inventory):
        if r.get('conversion_bucket')!='needs_conversion_diagnosis' or not r['behavior_confirmed_any']:continue
        raw=Path(r['packet']);receipt={'id':r['id']}
        try:
            with np.load(raw/'episode.npz') as pack: end=int(np.rint(pack['t'][-1]/.002));tail=len(pack['cmd'])-end
            assert 0<tail<17;receipt.update(last_observed_tick=end,unobserved_tail_controls=tail)
            geometry_check(raw,read(raw/'manifest.json'),r,allow_short_unobserved_tail=True);receipt['measured_starts']=r['measured_starts']
            adapter=structural if r['frozen_command_matches'] and r['supervision_check']=='verified_cmd' else preaction
            result=adapter(r,a.out,limits,allow_short_unobserved_tail=True)
            for seg in map(Path,result['segments']):
                import json
                lines=[json.loads(line) for line in (seg/'frames.jsonl').read_text().splitlines()]; assert all(q['tick']<end for q in lines)
            rows.append({**result,**receipt})
        except Exception as e:ex.append({**receipt,'error':str(e),'traceback':traceback.format_exc()})
    write(a.out/'candidate-index.json',dict(schema='measured-prefix-only-candidates-v1',status='staged only, not added to qualified shortlist',inventory_sha256=sha(a.inventory),rows=rows,exceptions=ex));print([(r['id'],r['eligible_starts']) for r in rows],[(r['id'],r['error'][:120]) for r in ex])
if __name__=='__main__':main()
