"""Native rolling trainer: verify a content-addressed revision against the frozen evaluation set and raw recordings."""
from pathlib import Path
from .dense_tape import read, sha
from .rolling_resident import require, digest
from .dense_render_request import CATALOG, CATALOG_SHA
from so101.episode_storage import require_training_admission


def admit(root, *, full=True):
    root=Path(root);store=root.parents[1];outputs=store.parent
    require(store.name=='resident-rolling-v1' and root.parent==store/'revisions','not a rolling store')
    rec=read(root/'receipt.json');files=rec['files'];c=read(root/'collection.json');summary=read(root/'summary.json');sources=read(root/'sources.json')
    require(root.name==rec['revision']==digest([c,summary,sources]) and set(files)=={'collection.json','sources.json','summary.json','split.json','normalization.json'} and all(sha(root/n)==v for n,v in files.items()),'unbound rolling contents')
    signed_path=Path(CATALOG);require(sha(signed_path)==CATALOG_SHA,'original validation catalog changed');old=read(signed_path)
    require(c['phase']=='rolling-recorded-v1' and all(c[k]==old[k] for k in ('validation_segments','reserved20_raw_entries','reserved20_manifest_sha256','robot_sha256','unavailable_validation_only')),'evaluation or rig changed')
    require(files['normalization.json']==sha(signed_path.parent/'normalization.json'),'scaler changed')
    held=c['validation_segments'];train=c['train_segments'];require(read(root/'split.json')=={'training':{'all':train},'validation':held} and c['successful_episodes']==train+held and len(set(train+held))==len(train+held),'split mismatch')
    for src in held:
        require(old['simulated_amodal_segments'][src]==c['simulated_amodal_segments'][src],'held offsets changed')
    if full:
        require_training_admission(train); denied={1720,1740};bad=set(); included={x.get('canonical_id',x['id']):x for x in sources if x['status']=='included'};seen=set()
        for entry in c['reserved20_raw_entries']:
            denied.add(entry['seed']);bad.update(entry.get(k) for k in ('recording_sha256','prefix_sha256','pile_sha256'))
        for src in held:
            md=read(Path(src)/'episode.json');r=old['recordings'][md['recording_id']];require(r==c['recordings'][md['recording_id']] and md['split']=='held' and md['frames_sha256']==sha(Path(src)/'frames.jsonl'),'held tape changed');denied.add(md['scene_seed']);bad.update(r[k] for k in ('recording_sha256','snapshot_sha256','pile_sha256'))
        bad.discard(None)
        for src in train:
            p=Path(src);md=read(p/'episode.json');rid=md['recording_id'];row=included[rid];r=c['recordings'][rid];raw=outputs/row['path'];pkt=Path(md['dense_recording']);h=row['recording_sha256']
            if rid.startswith('dense-four-s1750-'):
                from .rolling_legacy_admission import verify
                verify(outputs,row,md,r,denied,bad);require(sha(p/'frames.jsonl')==md['frames_sha256'],'legacy tape changed');seen.add(rid);continue
            m=read(raw/'manifest.json')
            require(md['split']=='train' and row['confirmed'] and row['hash_verified'] and m.get('training_admission') is not False and row.get('source_admission') is not False and sha(raw/'manifest.json')==row['source_manifest'],'unverified source '+rid)
            require(sha(raw/'episode.npz')==sha(pkt/'episode.npz')==md['recording_sha256']==r['recording_sha256']==h and sha(p/'frames.jsonl')==md['frames_sha256'],'recording or tape changed: '+rid)
            require(md['scene_seed']==row['seed']==m['seed'] and md['scene_seed'] not in denied and not bad.intersection(row.get(k) for k in ('recording_sha256','snapshot_sha256','pile_sha256','prefix_sha256')),'evaluation leakage: '+rid);seen.add(rid)
        require(seen==set(included),'missing included source')
    return {'version':'rolling-native-v1','store':str(store),'held_sha256':digest(held),'normalization_sha256':files['normalization.json'],'signed_validation_anchor':CATALOG_SHA}


def transition(state, current, checkpoint_path, lineage):
    from .resident_loader import VERSION as OLD
    from .dense_render_request import CATALOG_SHA
    log=state['log'];cfg=log['run_config'];identity=current['run_config']['dense_data_identity'];prior=cfg['dense_data_identity'];n=state['step'];receipt=read(lineage);require(sha(checkpoint_path)==receipt['training_state_sha256'] and n==receipt['step']==log['steps'][-1]['step'] and prior==receipt['dense_data_identity'],'unverified optimizer parent')
    require(state['optimizer']['state'] and all(int(v['step'])==n for v in state['optimizer']['state'].values()) and log['pile_consumed_cursor']==sum(x['batch_size'] for x in log['steps']),'optimizer/cursor mismatch')
    require(prior==identity or (prior.get('collection_sha256')==CATALOG_SHA and log['ready_shuffle_contract']==OLD),'unsupported lineage')
    require(cfg['validation_sources']==current['run_config']['validation_sources'] and log['dataset']['normalization']==current['dataset']['normalization'],'evaluation/scaler changed')
    changed={k:{'from':cfg[k],'to':v} for k,v in current['run_config'].items() if cfg.get(k)!=v}
    require(set(changed)<={'collection','output','validation_split','collection_sources_sha256','training_state','pile_sampler','dense_data_identity'},'non-data configuration changed: '+str(changed.keys()))
    log.setdefault('rolling_transitions',[]).append(dict(step=n,cursor=log['pile_consumed_cursor'],checkpoint=receipt['training_state_sha256'],changes=changed));cfg.update({k:v['to'] for k,v in changed.items()});log['dataset']=current['dataset']
