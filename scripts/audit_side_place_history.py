"""Read-only provenance audit for two historical PLACE recordings; no replay/decoding of pickle objects."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import pickletools
import zipfile
import numpy as np


def audit(outputs,relative):
    p=outputs/relative
    with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    replay=json.loads(p.with_suffix('.replay.json').read_text());assert replay['recording_sha']==h
    with np.load(p,allow_pickle=False) as z:
        t=z['t'];tick=np.rint(t/.002).astype(int);cmd=z['cmd'];q=z['q'];assert np.max(np.abs(t-.002*tick))<1e-8 and tick[0]==0 and tick[-1]==len(cmd) and np.all(np.diff(tick)>0) and q.shape==(len(t),6)
        stats=dict(npz_sha=h,recording=relative,keys=z.files,requested_shape=list(cmd.shape),observed_q_shape=list(q.shape),time_first_last_ticks=[int(tick[0]),int(tick[-1])],interval_histogram=dict(sorted(Counter(int(x) for x in np.diff(tick)).items())),missing_previous_application_index_examples=[int(x)-1 for x in tick[1:5]],replay_receipt_sha=hashlib.sha256(p.with_suffix('.replay.json').read_bytes()).hexdigest(),replay_keys=sorted(replay),exact_replay=replay['exact'],sibling_files=sorted(x.name for x in p.parent.iterdir()),archive_extra_fields={k:(str(z[k].dtype),list(z[k].shape)) for k in ('touch','phase','tick_phase','version')},archive_result_keys=sorted(json.loads(z['result'].item())))
    jaw=p.with_suffix('.npz.jaw.npy')
    if jaw.exists():
        with jaw.open('rb') as f:
            assert np.lib.format.read_magic(f)==(1,0);shape,order,dt=np.lib.format.read_array_header_1_0(f);assert dt.hasobject
            strings=sorted({arg for op,arg,_ in pickletools.genops(f) if op.name in ('SHORT_BINUNICODE','BINUNICODE','UNICODE') and isinstance(arg,str)})
        stats['jaw']={'n':shape[0],'keys_and_string_values':strings,'sha256':hashlib.sha256(jaw.read_bytes()).hexdigest()}
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('outputs',type=Path);args=parser.parse_args();print(json.dumps([audit(args.outputs,v) for v in ('side1723/s1725/bat55_easy.npz','side1723/s1723t109/place_seated.npz')],indent=2))
