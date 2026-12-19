"""Promote validated four-producer schedule to bounded broad SFT; preserve both reference runs and no duplicate optimizer."""
import argparse,os,subprocess,sys,time
from pathlib import Path
from run_signed_loader_comparison import trainers
from so101.control_model.dense_tape import read,write
from publish_dense_validation_history import publish


def main():
    p=argparse.ArgumentParser();p.add_argument('outputs',type=Path);a=p.parse_args();d=a.outputs;pilot=d/'original-entity-real-four-pile-parallel-20261219-a';s=d/'original-entity-real-four-pile-serial-20261219-a';run=d/'original-entity-real-four-pile-broad-20261219-a';seq=d/'four-pile-managed-comparison-20261219-b';assert (seq/'STOP').is_file() and not (pilot/'local_process.json').exists();assert read(d/'four-pile-native-corun-20261219-a/result.json')['status']=='passed';spec=read(pilot/'prepared.json');args=spec['argv'];assert args[1:3]==['-m','so101.train_entity_sim'] and args[args.index('--dense-pile-mode')+1]=='parallel';run.mkdir(exist_ok=False)
    for key,value in [('--output',run/'training'),('--training-state',run/'training/training_state.pt'),('--steps',1000)]:args[args.index(key)+1]=str(value)
    assert args[args.index('--dense-segment-seconds')+1]=='3000';spec['log_root']=str(run/'training');write(run/'prepared.json',spec)
    deadline=time.monotonic()+240
    while True:
        ss=read(s/'sync_status.json');assert ss['state'] in ('completed','running') and not (pilot/'local_process.json').exists();assert not (run/'STOP').exists() and not (s/'training/STOP').exists()
        if ss['state']=='completed' and not trainers():break
        if time.monotonic()>deadline:raise RuntimeError('No verified single-trainer boundary')
        time.sleep(2)
    assert ss['returncode']==0 and read(s/'training/sft_training.json')['steps'][-1]['step']==10
    env={**os.environ,**spec['env']};cmd=[sys.executable,'scripts/sync_gpu_dashboard.py','--local','--output',str(run),'--job-id',run.name,'--launch-command',str(run/'prepared.json')];first=second=watch=None
    with subprocess.Popen(cmd,env=env) as mon:
        while mon.poll() is None:
            if (run/'sync_status.json').is_file():
                st=read(run/'sync_status.json');live=trainers();assert not live or live==[st['pid']]
                if st['state']=='running' and live:
                    if first is None:first=st['heartbeat']
                    if second is None and st['heartbeat']-first>=19:
                        second=st['heartbeat'];write(run/'heartbeat-receipt.json',dict(pid=st['pid'],initial=first,next=second))
                    if watch is None:watch=subprocess.Popen([sys.executable,'-u','scripts/watch_dense_verified_states.py',str(run)],env=env)
            if (run/'training/validation_history.json').is_file():publish(run)
            time.sleep(3)
        assert mon.returncode==0 and second and watch and watch.wait(timeout=120)==0;publish(run)
if __name__=='__main__':main()
