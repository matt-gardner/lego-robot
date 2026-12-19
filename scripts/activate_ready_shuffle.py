"""Finite exact resume at an owner-requested boundary; no duplicate optimizer or retry."""
import argparse,os,shutil,subprocess,sys,time
from pathlib import Path
from run_signed_loader_comparison import trainers
from publish_dense_validation_history import publish
from so101.control_model.dense_tape import read,write,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('parent',type=Path);p.add_argument('run',type=Path);p.add_argument('lanes',type=int,choices=[4,8]);p.add_argument('--panel-owner',type=Path);p.add_argument('--sparse32',action='store_true');a=p.parse_args();parent=a.parent;run=a.run;training=(parent/'training').resolve(strict=True);marker=training/'STOP';text=('Graceful sparse 50-action source-window transition, owned by this launch session.\n' if a.sparse32 else 'Graceful ready-queue transition after current update/validation. Owned by batch-eight loader session.\n');assert marker.read_text()==text;run.mkdir(exist_ok=False);spec=read(parent/'prepared.json');args=spec['argv'];assert args[args.index('--dense-pile-mode')+1]=='parallel' and args[args.index('--batch-size')+1]=='8' and '--gradient-accumulation' not in args
    if a.sparse32:
        assert a.lanes==4;args[args.index('--batch-size')+1]='32';args[args.index('--micro-batch-size')+1]='32'
    if '--dense-ready-lanes' in args:args[args.index('--dense-ready-lanes')+1]=str(a.lanes)
    else:args.extend(['--dense-ready-lanes',str(a.lanes)])
    if a.panel_owner:
        owner=read(a.panel_owner/'owner.json');job=read(a.panel_owner/'job.json');assert owner['state']=='built' and owner['key']==job['key'] and Path(job['endpoint']).is_socket();spec['env']['SO101_SIGNED_PANEL_RAM_SOCKET']=job['endpoint']
    write(run/'prepared.json',spec);deadline=time.monotonic()+1800
    while True:
        status=read(parent/'sync_status.json');assert status['state'] in ('completed','running') and marker.read_text()==text
        if status['state']=='completed' and not trainers():break
        if time.monotonic()>deadline:raise TimeoutError('No verified terminal boundary; no launch')
        time.sleep(2)
    assert status['returncode']==0;log=read(training/'sft_training.json');n=log['steps'][-1]['step'];rec=read(parent/'checkpoint_receipt.json');h=sha(training/'training_state.pt');assert rec['step']==n and rec['training_state_sha256']==h and rec['adam_state_count']==172 and rec['retained']['fallback'];cursor=log['pile_consumed_cursor'];assert cursor==sum(r['batch_size'] for r in log['steps']);write(run/'transition.json',dict(parent=parent.name,step=n,next_example_count=cursor,state_sha256=h,physical_batch=int(args[args.index('--batch-size')+1]),lanes=a.lanes));shutil.copytree(parent/'verified_dense_states',run/'verified_dense_states',copy_function=os.link);shutil.copy2(parent/'checkpoint_receipt.json',run/'checkpoint_receipt.json');shutil.copy2(training/'sft_training.json',parent/'pre-transition-terminal.json');(run/'training').symlink_to(os.path.relpath(training,run),target_is_directory=True);assert marker.read_text()==text;marker.unlink()
    env={**os.environ,**spec['env']};first=second=watch=None
    with subprocess.Popen([sys.executable,'scripts/sync_gpu_dashboard.py','--local','--output',str(run),'--job-id',run.name,'--launch-command',str(run/'prepared.json')],env=env) as mon:
        while mon.poll() is None:
            if (run/'sync_status.json').is_file():
                st=read(run/'sync_status.json');live=trainers();assert not live or live==[st['pid']]
                if st['state']=='running' and live:
                    if first is None:first=st['heartbeat']
                    if second is None and st['heartbeat']-first>=19:second=st['heartbeat'];write(run/'heartbeat-receipt.json',dict(pid=st['pid'],initial=first,next=second))
                    if watch is None:watch=subprocess.Popen([sys.executable,'-u','scripts/watch_dense_verified_states.py',str(run)],env=env)
            if (training/'validation_history.json').is_file():publish(run)
            time.sleep(3)
        assert mon.returncode==0 and second and watch and watch.wait(timeout=120)==0;publish(run)
if __name__=='__main__':main()
