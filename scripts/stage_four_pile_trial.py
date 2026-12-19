"""Prepare paired bounded loader trials. Does not launch anything or alter the active run."""
import argparse
from pathlib import Path
from so101.control_model.dense_tape import read,write


def main():
    p=argparse.ArgumentParser();p.add_argument('parent',type=Path);a=p.parse_args();parent=a.parent;assert parent.name=='original-entity-real-signed-v3-20261219-a';root=Path(__file__).resolve().parents[1]
    for mode in ('serial','parallel'):
        trial=parent.parent/f'original-entity-real-four-pile-{mode}-20261219-a';spec=read(parent/'prepared.json');args=spec['argv'];assert args[1:3]==['-m','so101.train_entity_sim'];trial.mkdir(exist_ok=False)
        for k,v in [('--output',trial/'training'),('--training-state',trial/'training/training_state.pt'),('--steps',10)]:args[args.index(k)+1]=str(v)
        args.extend(['--dense-pile-mode',mode,'--dense-pile-parent',str(parent)]);spec.update(cwd=str(root),log_root=str(trial/'training'));spec['env']['PYTHONPATH']=str(root/'src');write(trial/'prepared.json',spec);write(trial/'protocol.json',dict(mode=mode,parent_rule='verified terminal signed-v3 A weights only; fresh optimizer/RNG/phase step',schedule_seed=61000,training_updates=10,validation_every=5,original_held_set='274d03a05a722178daae8473add4606e8997a7d570b5f3d1ad1f073427ed46f4',cold_setup_included=True,concurrent_trainers=1,status='prepared_not_launched'));print(trial)
if __name__=='__main__':main()
