"""Count-only CPU diagnostic. Do not write a geometry cache or change sampling."""
import argparse,json,collections
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from so101.control_model.dense_tape import read,write
from so101.control_model.live_amodal import LiveAmodal
from so101.live_dense_photo import PROFILES


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();cat=read(a.run/'collection/collection.json');doc={}
    with np.load(PROFILES/'dense_arm_visual_v1.npz') as z:rig=json.loads(z['meta'].item())
    for subset in ('train_segments','validation_segments'):
        stats=collections.defaultdict(collections.Counter)
        for path in cat[subset]:
            ep=Path(path);md=read(ep/'episode.json');raw=Path(md['dense_recording']);frozen=read(raw/'frozen_command_source.json');r=stats[md['task']];rows=[json.loads(line) for line in (ep/'frames.jsonl').read_text().splitlines()];goal=None
            if md['task'] in ('push','place'):
                xy=frozen['goal_xy'];xy=list(map(float,xy.split(','))) if isinstance(xy,str) else xy;goal=np.array([*xy,-.003])
            with np.load(raw/'episode.npz') as z:s=SimpleNamespace(target_index=int(z['target']),target_part=frozen['target_part'],_links=z['links'],_bodies=z['bodies'],_rig=rig,goal=goal,phrase=md['task'])
            g=LiveAmodal(raw,s)
            for i in cat['simulated_amodal_segments'][path]['eligible_offsets']:
                f=rows[i]['source_frame'];b=g.boxes(s,f,allow_missing=True,signed=True);old=g.boxes(s,f,allow_missing=True,signed=False);r['action_starts']+=1;r['current_complete']+=all(x is not None for x in b);r['incomplete_current']+=any(x is None for x in b);r['behind_recovers_current_complete']+=all(x is not None for x in b) and any(x is None for x in old)
        doc[subset]=stats
    write(a.run/'coverage.json',doc);print(json.dumps(doc))
if __name__=='__main__':main()
