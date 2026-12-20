"""Read the four measured, hash-bound s1750 exports without changing original grades."""
import json
from pathlib import Path
import os
import tempfile
import numpy as np
from overnight_pause_index import make_index
from so101.control_model.dense_tape import read,write,sha,starts,convert


def export_record(outputs, published_outputs, dest, published, task, limits, digest):
    root=outputs/'dense-four-s1750';ex=root/'input-examples-v1'/task;receipt=read(ex/'EXPORT_RECEIPT.json');m=read(ex/'private/manifest.json');identity=read(root/'identity.json');h=receipt['source_sha256'];source=root/Path(m['source']).relative_to(next(x for x in Path(m['source']).parents if x.name=='dense-four-s1750'))
    if not (receipt['all_replay_frames_exact'] and receipt['source_target_binding_checked'] and m['source_sha256']==sha(source)==h==sha(ex/'private/episode.npz') and receipt['command']==m['command']==task):raise ValueError('legacy native replay/target/source mismatch')
    for name,value in receipt['sha256'].items():
        if sha(ex/name)!=value:raise ValueError('legacy export hash mismatch: '+name)
    bind=read(ex/'public/source_binding.json');public=read(ex/'public/public_command.json');assert bind['source_tick']==0 and public['source_timestamp']==0 and public['phrase']==task
    rid='dense-four-s1750-'+source.stem;key=digest(['s1750-export-1',rid,h,sha(ex/'EXPORT_RECEIPT.json'),sha(ex/'private/manifest.json'),sha(root/'identity.json')]);folder=dest/'objects'/key;final=published/'objects'/key;grade={'energy':receipt['all_original_flags'],'export_admitted':receipt['admitted'],'export_training':receipt['training'],'warnings':receipt['reasons']};rec=dict(group=m['split_group'],command=task,recording_sha256=h,pile_sha256=identity['pile_sha256'],snapshot_sha256=None,original_grade=grade)
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=(dest/'objects').resolve()) as temp:
            work=Path(temp)/'new';packet=work/'packet';(packet/'public').mkdir(parents=True);files={'episode.npz':source,'public/native_causal.npz':ex/'public/native_causal.npz'}
            for name,src in files.items():(packet/name).symlink_to(src)
            frozen=dict(command=task,source_tick=0,target_index=m['target_index'],target_part=m['target_part'],goal_xy=m.get('goal_xy'));write(packet/'frozen_command_source.json',frozen)
            if task in ('place','push'):
                with np.load(source) as z:np.testing.assert_allclose(np.array(frozen['goal_xy'].split(','),float),z['goal'][:2],rtol=0,atol=1e-7)
            _,plan=make_index(source,allow_short_unobserved_tail=True);claim=dict(id=rid,command=task,seed=1750,recording_sha256=h);paths=convert(packet,ex/'supervision',grade,work/'tapes',m['split_group'],'train',limits,claim,plan);segments=[]
            for value in paths:
                p=Path(value);md=read(p/'episode.json');md.update(dense_recording=str(final/'packet'),original_packet=str(published_outputs/(ex/'private').relative_to(outputs)));write(p/'episode.json',md);rows=list(map(json.loads,(p/'frames.jsonl').read_text().splitlines()));segments.append(dict(path=str(final/p.relative_to(work)),offsets=starts(rows,4,50),frames_sha256=md['frames_sha256']))
            for name,src in files.items():
                p=packet/name;p.unlink();p.symlink_to(os.path.relpath(published_outputs/src.relative_to(outputs),final/p.parent.relative_to(work)))
            write(work/'receipt.json',dict(segments=segments,grade=grade));work.rename(folder)
    segments=read(folder/'receipt.json')['segments'];rec['segments']=[s['path'] for s in segments];return rid,h,key,rec,segments
