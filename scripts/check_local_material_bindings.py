"""CPU binding/geometry sanity only; never render, time RGB or claim GPU speed."""
import argparse
import gc
import json
from pathlib import Path
import drjit as dr
from bench_scene_local_materials import Shared,trial,w

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode',type=Path);args=p.parse_args();rows=[]
    for tag,cls in [('A',w.DenseWristScene),('B',Shared)]:
        rows.append(trial(cls,args.episode,0,tag,0,geometry_only=True));gc.collect();dr.sync_thread();dr.flush_malloc_cache()
    print(json.dumps(rows,sort_keys=True));assert rows[0]['manifest']==rows[1]['manifest'] and rows[0]['requests']==rows[1]['requests'] and rows[0]['bound_objects']>rows[1]['bound_objects']
