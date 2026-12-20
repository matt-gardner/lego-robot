"""Independent reader for original seed-1750 replay exports (not collector manifests)."""
from pathlib import Path
from .rolling_resident import require
from .dense_tape import read,sha


def verify(outputs,row,md,rec,denied,bad):
    rid=md['recording_id'];task=md['task'];source=(outputs/row['path']).resolve(strict=True);root=outputs/'dense-four-s1750';ex=root/'input-examples-v1'/task;private=ex/'private';m=read(private/'manifest.json');r=read(ex/'EXPORT_RECEIPT.json');identity=read(root/'identity.json');h=md['recording_sha256'];pkt=Path(md['dense_recording']);orig=read(pkt/'frozen_command_source.json')
    def recorded(s):
        p=Path(s);return root/p.relative_to(next(x for x in p.parents if x.name=='dense-four-s1750'))
    require(source==recorded(m['source']) and source.is_relative_to(root) and Path(md['original_packet'])==private and rid==row['canonical_id']=='dense-four-s1750-'+source.stem,'legacy source identity mismatch')
    require(sha(source)==sha(private/'episode.npz')==sha(pkt/'episode.npz')==m['source_sha256']==r['source_sha256']==rec['recording_sha256']==row['recording_sha256']==h,'legacy original/replay digest mismatch')
    energy=recorded(m['energy_receipt']);require(sha(energy)==m['energy_receipt_sha256'],'legacy grading receipt changed');v=read(energy);out=v['command_outcome'];key={'view':'pass','push':'pass','grasp':'grasp_pass','place':'placed'}[task]
    require(v['bit_exact_all'] and v['sha256']==h and out.get(key) is True and out['target']==md['target']==m['target_index']==orig['target_index'] and out['part']==orig['target_part']==m['target_part'],'legacy outcome or target mismatch')
    require(r['all_replay_frames_exact'] and r['source_target_binding_checked'] and (sha(pkt/'public/native_causal.npz')==sha(ex/'public/native_causal.npz')) and all(sha(ex/k)==v for k,v in r['sha256'].items()),'legacy measured causal data changed')
    require(m.get('training_admission') is not False and m.get('split') is None and r['split'] is None and orig['source_tick']==0 and orig['command']==r['command']==task and rec['original_grade']['export_training']==r['training'] and rec['original_grade']['export_admitted']==r['admitted'],'source restriction, command or historical flag mismatch')
    require(md['scene_seed']==1750 and 1750 not in denied and md['split']=='train' and md['recording_sha256'] not in bad and rec['pile_sha256']==v['pile_sha256']==identity['pile_sha256'] and rec['pile_sha256'] not in bad and m['split_group']==r['split_group']==rec['group']=='list26:seed_01750','legacy evaluation leakage')
