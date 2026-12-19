"""Verify actual staged windows against frozen families/prefixes. Does not grant train admission or fit normalization."""
import argparse
import collections
from pathlib import Path
import json
from so101.control_model.dense_tape import read,write,sha,starts


def keys(r):
    return {r.get(k) for k in ('recording_sha256','pile_sha256','snapshot_sha256','prefix_sha256')} - {None,''}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('outputs','records','old_collection','frozen_manifest','out'):p.add_argument(arg,type=Path)
    p.add_argument('indices',nargs='+',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    inv=read(a.records); old=read(a.old_collection); frozen=read(a.frozen_manifest)
    assert sha(a.frozen_manifest)=='2cbf8112de9948b2cad03ffe76cfcbb45c2fd1d902422fcd70f445d2c2bab736' and len(frozen['entries'])==20
    seed_deny=set(frozen['excluded_from_training_seeds'])|{1720,1740}; deny=set();sources={}
    for e in frozen['entries']:
        m=read(a.outputs/e['source_packet']/'manifest.json'); assert sha(a.outputs/e['source_packet']/'episode.npz')==e['recording_sha256']
        deny.update(keys(e)|keys(m)); seed_deny.add(e['seed'])
    for r in inv:
        if r.get('holdout_excluded'): deny.update(keys(r));seed_deny.add(r['seed'])
    for name,r in old['recordings'].items():
        if set(r['segments']).issubset(old['train_segments']):sources[name]=r['segments']
        else: assert set(r['segments']).issubset(old['validation_segments'])
    assert len(sources)==5
    byid={r['id']:r for r in inv};assert len(byid)==len(inv)
    for idx in a.indices:
        for r in read(idx)['rows']:
            assert r['id'] not in sources;sources[r['id']]=r['segments']
    audits=[];windows={}; info={}; checks=[]
    for rid,paths in sources.items():
        r=byid[rid];raw=Path(r['packet']);m=read(raw/'manifest.json'); f=raw/'episode.npz'; digest=sha(f)
        assert digest==r['recording_sha256'] and r['hash_verified'] and r['seed']==m['seed'] and not r['holdout_excluded'] and r['original_success'] is True and r['behavior_confirmed_any']
        assert r['seed'] not in seed_deny and not deny.intersection(keys(r)|keys(m)), rid
        spans=[]; digests=[]
        for ep in map(Path,paths):
            md=read(ep/'episode.json'); framefile=ep/'frames.jsonl';rows=[json.loads(line) for line in framefile.read_text().splitlines()]; assert sha(framefile)==md['frames_sha256'] and sha(Path(md['dense_recording'])/'episode.npz')==digest==md['recording_sha256'] and md['scene_seed']==r['seed'] and md['task']==r['command']
            ticks=[v['tick'] for v in rows]; assert all(y>x for x,y in zip(ticks,ticks[1:]));assert [v['source_frame'] for v in rows]==list(range(*md['range_observations']))
            ids=starts(rows,4,50);assert len(ids)==md['eligible_starts'];spans.extend((ticks[i-3],ticks[i],ticks[i+50]) for i in ids); digests.append(md['frames_sha256'])
        assert len({i for _,i,_ in spans})==len(spans)==r['measured_starts'];windows[rid]=spans;info[rid]=r
        audits.append(dict(id=rid,command=r['command'],seed=r['seed'],recording_sha256=digest,segment_count=len(paths),segment_frame_digests=digests,eligible_starts=len(spans),from_historical_five=r['current']))
    for rid,r in info.items():
        if not (r.get('prefix_ticks') or r.get('prefix_sha256') or r.get('prefix_source')):continue
        parent=r.get('resolved_prefix_id');prefix=r['prefix_ticks'];assert parent and prefix and byid[parent]['recording_sha256']==r['prefix_sha256'] and byid[parent]['seed']==r['seed'] and not byid[parent]['holdout_excluded']
        receipt=Path(r['packet'])/'prefix_exact.json';pr=read(receipt);assert pr['controls']==prefix and pr['all_pose_joint_link_comparisons_exact'] is True
        spans=windows[rid]; ps=set(windows.get(parent,[]));checks.append(dict(child=rid,parent=parent,prefix_end_tick=prefix,receipt_sha256=sha(receipt),windows_with_history_touching_prefix=sum(h<prefix for h,i,e in spans),starts_in_prefix=sum(i<prefix for h,i,e in spans),windows_wholly_in_prefix=sum(e<=prefix for h,i,e in spans),same_parent_time_span_and_wholly_in_prefix=sum(e<=prefix and (h,i,e) in ps for h,i,e in spans),parent_staged=parent in windows))
    totals=collections.Counter(); totals.update({k:sum(r[k] for r in audits) for k in ('eligible_starts','segment_count')});totals.update(recordings=len(audits),families=len({r['seed'] for r in audits}))
    write(a.out/'split-audit.json',dict(schema='explicit-candidate-split-audit-v1',status='not training-use admission; validation scaler not fitted',frozen_manifest_sha256=sha(a.frozen_manifest),old_collection_sha256=sha(a.old_collection),input_sha256={str(x):sha(x) for x in [a.records,*a.indices]},denied_seeds=sorted(seed_deny),frozen_entries=frozen['entries'],prior_validation_segments=old['validation_segments'],totals=dict(totals),records=audits,prefix_audit=checks))
    print(dict(totals),checks)
if __name__=='__main__':main()
