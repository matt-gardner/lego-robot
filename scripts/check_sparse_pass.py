"""CPU sparse inventory without renderer or model construction."""
import argparse,json
from pathlib import Path
from so101.control_model.dense_tape import read
from so101.control_model.pile_window_schedule import WindowSchedule
from so101.control_model.sparse_windows import SparsePass
from so101.control_model.simulation_dataset import EntityTrajectoryDataset

def main():
    p=argparse.ArgumentParser();p.add_argument('catalog',type=Path);p.add_argument('--save-balanced-plan',type=Path);a=p.parse_args();c=a.catalog;cat=read(c/'collection.json');ds=EntityTrajectoryDataset(c,50,4,normalization=read(c/'normalization.json'),excluded_sources=tuple(cat['validation_segments']),wrist_rgb_provider=lambda *_:None,current_rgb_only=True);s=SparsePass(WindowSchedule(ds,cat,61000),ds,c);_,r=s.select(0);print(json.dumps({k:v for k,v in r.items() if k!='indices_by_pile'}))
    if a.save_balanced_plan:
        from so101.control_model.balanced_sparse import balanced,TASKS
        from so101.control_model.dense_tape import write
        batches,report=balanced(s,0);keys=set();unique=set()
        for b in batches:
            for t in TASKS:
                assert len(b[t])==8
                for i in b[t]:
                    assert s.rows[i][3]==t and i not in unique and not keys&s.intervals(i);keys.update(s.intervals(i));unique.add(i)
        write(a.save_balanced_plan,report);print('actual planned updates',len(batches),'rows',len(keys),'max intersect 0',report['task_pile_matrices'][0])
if __name__=='__main__':main()
