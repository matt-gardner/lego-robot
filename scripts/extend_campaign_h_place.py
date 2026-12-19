"""Extend versioned source index with the five H PLACE request-provenance checks; preserve prior catalog, holdouts and grades."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from overnight_pause_index import make_index
from so101.control_model.dense_tape import read,write,sha,convert


def main():
    p=argparse.ArgumentParser();p.add_argument('outputs',type=Path);p.add_argument('previous',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d,old,out=a.outputs,a.previous,a.out;out.mkdir(exist_ok=False);source=read(old/'sources.json');byid={r['id']:r for r in source};index=read(old/'converted-source-index.json');audit=old/'h-requested-action-audit.jsonl';assert sha(audit)=='8f9e3eef4915116e5d499d235acbb6adf8d73f21737637564c6a0ef38d28290b';claims=list(map(json.loads,audit.read_text().splitlines()));assert len(claims)==5;limits=np.array([j['range'] for j in read(d/'dense-pick/scan/robot-6d84c235.json')['joints']]);add=[]
    for c in claims:
        rid=c['id'];r=byid[rid];raw=Path(r['packet']);m=read(raw/'manifest.json');assert not r['holdout_excluded'] and r['behavior_confirmed_any'] and r['shard']=='H' and r['command']=='place' and m.get('training_admission') is not False and c['sha256']==sha(raw/'episode.npz')==m['recording_sha256']==r['recording_sha256'];binding=read(raw/'frozen_command_source.json');assert binding['source_tick']==0 and binding['bound_before_original_reset_actions'] is True and binding['target_index']==m['target_index'];goal=np.array(list(map(float,binding['goal_xy'].split(','))));assert goal.shape==(2,) and np.isfinite(goal).all()
        _,plan=make_index(raw/'episode.npz',allow_short_unobserved_tail=True);row=out/'packets'/rid;(row/'public').mkdir(parents=True);(row/'public/native_causal.npz').symlink_to(raw/'native_causal.npz');(row/'episode.npz').symlink_to(raw/'episode.npz');(row/'frozen_command_source.json').symlink_to(raw/'frozen_command_source.json');(row/'h-requested-action-audit.jsonl').symlink_to(audit)
        with np.load(raw/'native_causal.npz') as z:ticks=z['obs_to_tick'];suffix=int(np.searchsorted(ticks,c['prefix_ticks']))
        plan['segments']=[[max(l,suffix-3),h] for l,h in plan['segments'] if h-max(l,suffix-3)>=55];paths=convert(row,raw,r,out/'tapes',r['family'],'train',limits,r,plan,target_source='h_place_ff_verified');count=0
        for path in paths:
            ep=Path(path);md=read(ep/'episode.json');rows=list(map(json.loads,(ep/'frames.jsonl').read_text().splitlines()));assert rows[3]['tick']>=c['prefix_ticks'];count+=md['eligible_starts']
        r.update(status='new_verified_tape',segments=paths,requested_action_provenance='original servo cmd[k], audited algebraically against physical sidecar (not an independent raw request stream)',action_receipt_sha256=sha(audit),supervision_starts_at_or_after_tick=c['prefix_ticks']);r.pop('exception',None);add.append(dict(id=rid,sha256=c['sha256'],task='place',segments=paths,starts=count,source_admission=m.get('training_admission'),original_behavior=r['original_success'],original_energy=r['energy_checks']))
    index['rows']+=add;assert len(index['rows'])==len({r['sha256'] for r in index['rows']});write(out/'converted-source-index.json',index);write(out/'sources.json',source);shutil.copy2(old/'signed-place-endpoints.json',out/'signed-place-endpoints.json');write(out/'extension.json',dict(previous_sha256=sha(old/'converted-source-index.json'),action_audit_sha256=sha(audit),added=add,unchanged_holdouts=True));print([(r['id'],r['starts']) for r in add])
if __name__=='__main__':main()
