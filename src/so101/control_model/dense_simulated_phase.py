"""Exact studio synthetic-command SFT phase. This decision never changes original grades or earlier admission receipts."""
from pathlib import Path
from so101.control_model.dense_tape import read,sha
from so101.episode_storage import require_training_admission


def require_simulated_phase(c,qpath,split):
    if __debug__ is False:raise RuntimeError('Assertions required for dense evidence verification')
    q=read(qpath);cat=read(c/'collection.json');signed=cat['phase']=='simulated-signed-command-sft-v3'
    if signed:
        assert sha(qpath)=='7316a01550c839972463185d536c69162397ea2a8d1f85ed031ae260ed0d4b2e' and q['schema']=='dense-simulated-signed-planner-wrist-v3'
        catalog_hash='7d5f72721a7deeb97b8b7f1b5dc547ab3a1c0714f22e01c170e2abd5c36564e4';stage_hash='fc0ff53aa8195a974d7e404849d0a7d03f6529de88aba8bb9d1b8f009f4e3e29'
    else:
        assert sha(qpath)=='ce1a8f1f45634643baf8f9e46f87e5e8fc6e5bac1f6cdb8c3d315fd2d24c8f04' and q['schema']=='dense-simulated-planner-wrist-v1' and cat['phase']=='simulated-planner-command-sft-v1'
        catalog_hash='ae945c6c4f20999e8e690fa02cbd473e39f7e29ad2fbadc44d59cc51333fa002';stage_hash='de933152409e15780d31a05e3212e6444c5528b5e75187a8c4d065fd5d4d5e9c'
    assert sha(c/'collection.json')==q['collection_sha256']==catalog_hash and sha(c/'split.json')==q['split_sha256'] and sha(c/'normalization.json')==q['normalization_sha256'] and sha(c/'staging-receipt.json')==stage_hash
    assert sha(q['one_image_forward_path'])==q['one_image_forward_sha256']=='05f57c0f7754f97db9fc5b5e29c97f590c3db7cfa13576e32abcbfd5a8d4ace2';assert sha(q['source_decision_path'])==q['source_decision_sha256']=='41202fb31315653e439abc6046bd9e3633ef4b120e1312e533e79ebc620892e1';assert sha(q['source_audit_path'])==q['source_audit_sha256']=='d04309717e836a38d8ef9c3fc35dc9101507dddf8f6d97d0d7b1bf5755ff4c5e';assert sha(q['historical_use_path'])=='e1bed289efb7edd662b50d79b56fd67ae30703c342ae9e629fcea688cea70e22';assert cat['reserved20_manifest_sha256']==q['frozen_manifest_sha256']=='2cbf8112de9948b2cad03ffe76cfcbb45c2fd1d902422fcd70f445d2c2bab736';assert len(cat['reserved20_raw_entries'])==20
    dec=read(q['source_decision_path']);dr={r['id']:r for r in dec['rows']}; ar={r['id']:r for r in read(q['source_audit_path'])['records']};hist=read(q['historical_use_path'])['recordings'];expected=set(dec['shortlist'])|set(hist);assert len(expected)==34 and set(q['train_ids'])<=expected and len(q['train_ids'])==(34 if signed else 18)
    train=cat['train_segments'];val=cat['validation_segments'];assert split['training']['all']==train and split['validation']==val and cat['successful_episodes']==train+val and len(set(train+val))==len(train)+len(val);require_training_admission(train)
    seen=set();seeds=set();denied={1720,1740}|{e['seed'] for e in cat['reserved20_raw_entries']};deny_hash={v for e in cat['reserved20_raw_entries'] for v in (e['recording_sha256'],e.get('prefix_sha256'),e['pile_sha256']) if v};seenhash=set()
    for path in train+val:
        p=Path(path);md=read(p/'episode.json');rid=md['recording_id'];r=cat['recordings'][rid];h=r['recording_sha256'];assert md['recording_sha256']==h and sha(p/'frames.jsonl')==md['frames_sha256'] and md['split']==('train' if path in train else 'held');ref=cat['simulated_amodal_segments'][path];assert set(ref)=={'eligible_offsets'} and ref['eligible_offsets']==sorted(set(ref['eligible_offsets']))
        if path in val:
            denied.add(md['scene_seed']);deny_hash.update((h,r['pile_sha256'],r['snapshot_sha256']));continue
        assert rid in expected and ar[rid]['recording_sha256']==h and md['frames_sha256'] in ar[rid]['segment_frame_digests'];raw=Path(md['original_packet']);m=read(raw/'manifest.json');assert sha(raw/'episode.npz')==sha(Path(md['dense_recording'])/'episode.npz')==h and m.get('training_admission') is not False and m['seed']==md['scene_seed']
        if rid in hist:assert hist[rid]==h
        else:
            row=dr[rid];assert row['usable_for_live_qualification'] and not row['reasons'] and not row['static_flags_target'] and all(sha(raw/k)==v for k,v in row['inputs_used'].items())
        seeds.add(md['scene_seed']);seenhash.update((h,r['pile_sha256'],r['snapshot_sha256']));seen.add(rid)
    assert seen==expected and seeds.isdisjoint(denied) and seenhash.isdisjoint(deny_hash)
    return q
