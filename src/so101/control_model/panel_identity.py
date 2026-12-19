"""Identity of the fixed signed-v3 held-out materialization, independent of trainer weights or training loader."""
import hashlib,json,os
from pathlib import Path
from importlib.metadata import version
import torch
from .dense_tape import read,sha
from .panel_ram import EXPECTED,FORMAT,encoded


def identity(ds,collection,seed,mode,manifest):
    from so101.live_dense_photo import PROFILES,DEFAULT_LDRAW
    from . import dense_wrist,live_amodal,simulation_dataset
    from so101 import live_dense_photo,experimental_wrist_replay,dense_planar_print
    import inspect
    protocol={k:manifest[k] for k in ('version','members','normalization','depth_mode')};panel=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    assert panel==manifest['id']==EXPECTED and manifest['version']=='simulated-signed-command-all-actions-v3' and ds.current_rgb_only and mode==manifest['depth_mode']=='blind' and manifest['normalization']==ds.normalization();catalog=read(collection/'collection.json');assert len(manifest['members'])==21
    by={}
    for ix,(ei,f) in enumerate(ds.samples):
        path,e,rows=ds.episodes[ei];by.setdefault(e['recording_id'],[]).append((path,e,rows,f))
    assert sorted(by)==[m['id'] for m in manifest['members']];extra=[]
    for m in manifest['members']:
        ident=m['id'];choices=by[ident];path,e,rows,f=choices[len(choices)//2];frame=rows[f];raw=Path(e['dense_recording']);assert e['split']=='held' and str(path) in catalog['validation_segments'] and m['recording']==e['recording_sha256'] and frame['tick']==m['tick'] and frame['source_frame']==m['source_frame'] and m['history_frames']==[frame['source_frame']] and m['seed']==int(hashlib.sha256((str(seed)+ident).encode()).hexdigest()[:8],16);extra.append([e['frames_sha256'],sha(raw/'frozen_command_source.json')])
    root=Path(os.environ.get('SO101_LDRAW_SOURCE',DEFAULT_LDRAW));files=[root/'complete.zip',root/'ldraw/LDConfig.ldr',PROFILES/'dense_arm_visual_v1.npz',PROFILES/'pile_pathtrace_v1.json'];code=[dense_wrist.DenseWristScene,live_amodal.LiveAmodal,live_amodal.project,live_dense_photo.RecordedPhotoRenderer,live_dense_photo._Library,experimental_wrist_replay.ReplayWristScene,dense_planar_print,simulation_dataset.EntityTrajectoryDataset._image,simulation_dataset.EntityTrajectoryDataset.__getitem__];parts=dict(schema=FORMAT,set_id=panel,member_tapes_and_bindings=extra,catalog=sha(collection/'collection.json'),split=sha(collection/'split.json'),normalization=sha(collection/'normalization.json'),render_resources=[sha(p) for p in files],render_box_packing=[hashlib.sha256(inspect.getsource(c).encode()).hexdigest() for c in code],test_protocol='existing supervised_batch_losses with per-member fixed torch and MPS seeds; batch1; noise unmodified',versions={p:version(p) for p in ('torch','numpy','drjit','mitsuba','safetensors')},renderer='metal_ad_rgb/320x240/1024/256/first-hit;one current RGB; signed full CAD+disk;hist4/f50;blind');return hashlib.sha256(encoded(parts)).hexdigest(),parts
