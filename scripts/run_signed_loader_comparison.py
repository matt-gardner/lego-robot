"""Finite launch-owner sequence: after the separate terminal-state rollout, gate and compare two prepared runs. No retries."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
import psutil
from so101.control_model.dense_tape import read,write
from publish_dense_validation_history import publish


def trainers():
    pids=[]
    for p in psutil.process_iter(['cmdline']):
        argv=p.info['cmdline'] or []
        if ['-m','so101.train_entity_sim'] in [argv[i:i+2] for i in range(len(argv)-1)]:pids.append(p.pid)
    return pids


def check_free(parent,runs):
    if trainers():raise RuntimeError('A trainer is already running')
    if any((p/'STOP').exists() or (p/'training/STOP').exists() for p in [parent,*runs]):raise RuntimeError('Operator stop file present')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('out',type=Path);p.add_argument('--evaluation-pid',required=True,type=int);a=p.parse_args();parent=a.parent;assert parent.name=='original-entity-real-signed-v3-20261219-a';root=Path(__file__).resolve().parents[1];assert Path.cwd().resolve()==root
    runs=[parent.parent/f'original-entity-real-four-pile-{mode}-20261219-a' for mode in ('serial','parallel')];out=a.out;out.mkdir(exist_ok=False); py=sys.executable; env={**os.environ,**read(parent/'prepared.json')['env']};evaldir=parent.parent/'entity-signed-stationary-s1875-20261219-a';deadline=time.monotonic()+3600
    def record(state,**kw):write(out/'sequence-status.json',dict(state=state,at=time.time(),**kw))
    try:
        record('waiting_for_existing_segment_and_separate_rollout')
        while True:
            if any((p/'STOP').exists() or (p/'training/STOP').exists() for p in [out,parent,*runs]):raise RuntimeError('Operator stop')
            if not psutil.pid_exists(a.evaluation_pid):break
            if time.monotonic()>deadline:raise TimeoutError('No rollout boundary in window')
            time.sleep(10)
        status=read(parent/'sync_status.json');result=read(evaldir/'measurement.json');rec=read(parent/'checkpoint_receipt.json');assert status['state']=='completed' and status['returncode']==0 and result['status']=='bounded_horizon_completed' and len(result['policy_intervals'])==50 and result['checkpoint_sha256']==rec['training_state_sha256'];check_free(parent,[out,*runs]);record('native_qualification')
        with (out/'native-qualification.log').open('x') as f:subprocess.run([py,'-u','scripts/qualify_dense_render_pool.py'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=2400)
        import json
        passed=any(json.loads(l).get('status')=='passed' for l in (out/'native-qualification.log').read_text().splitlines() if l.startswith('{'));assert passed
        for run in runs:
            check_free(parent,[out,*runs]);spec=read(run/'prepared.json');assert spec['argv'][1:3]==['-m','so101.train_entity_sim'] and spec['argv'][spec['argv'].index('--steps')+1]=='10' and spec['max_seconds']==3600;assert not (run/'local_process.json').exists() and not (run/'training').exists();record('managed_training',run=run.name)
            cmd=[py,'scripts/sync_gpu_dashboard.py','--local','--output',str(run),'--job-id',run.name,'--launch-command',str(run/'prepared.json')];watch=None;first=second=None
            with (out/(run.name+'.log')).open('x') as f,subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT) as monitor:
                while monitor.poll() is None:
                    if (run/'sync_status.json').is_file():
                        s=read(run/'sync_status.json')
                        if s['state']=='running':
                            live=trainers();assert not live or live==[s['pid']],live
                            if first is None and live:first=s['heartbeat']
                            if second is None and first is not None and live and s['heartbeat']-first>=19:second=s['heartbeat'];write(out/(run.name+'-heartbeat.json'),dict(pid=s['pid'],initial=first,second=second))
                            if watch is None:watch=subprocess.Popen([py,'-u','scripts/watch_dense_verified_states.py',str(run)],env=env,stdout=f,stderr=subprocess.STDOUT)
                    if (run/'training/validation_history.json').is_file():publish(run)
                    time.sleep(3)
                assert monitor.returncode==0 and watch is not None and second is not None
                assert watch.wait(timeout=120)==0
            assert publish(run)==[5,10] and read(run/'checkpoint_receipt.json')['step']==10 and read(run/'sync_status.json')['state']=='completed'
        subprocess.run([py,'scripts/report_four_pile_trial.py',*map(str,runs),str(out/'comparison.json')],env=env,check=True);record('completed')
    except BaseException as e:
        record('stopped_without_retry',error=f'{type(e).__name__}: {e}');raise
if __name__=='__main__':main()
