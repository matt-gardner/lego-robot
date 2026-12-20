"""One exclusive, already-requested graceful schema continuation; never rewind a log-only tail."""
import argparse,fcntl,os,subprocess,sys,time
from pathlib import Path
from so101.control_model.dense_tape import read,sha,write
from watch_rolling_intake import poll
from publish_entity_checkpoint_receipt import publish

def main():
    p=argparse.ArgumentParser();p.add_argument('parent',type=Path);p.add_argument('dest',type=Path);a=p.parse_args();src=a.parent;dst=a.dest;store=src.parent/'resident-rolling-v1';require_stop=src/'training/STOP';assert require_stop.is_file() and not dst.exists()
    while read(src/'sync_status.json')['state']=='running':time.sleep(2)
    status=read(src/'sync_status.json');assert status['state']=='completed' and status['returncode']==0;log=read(src/'training/sft_training.json');assert log['status']=='stopped';n=log['steps'][-1]['step'];receipt=publish(src);assert receipt['step']==n and receipt['rolling_revision']==log['ready_checkpoint_plan']['pin'];pid=read(src/'local_process.json')['pid'];assert subprocess.run(['ps','-p',str(pid)],capture_output=True).returncode!=0
    poll(store,src,legacy=True);repo=Path(__file__).resolve().parents[1];subprocess.run([sys.executable,str(repo/'scripts/stage_rolling_continuation.py'),str(src),str(dst),'--revision',receipt['rolling_revision']['revision']],check=True)
    argv=[sys.executable,str(repo/'scripts/sync_gpu_dashboard.py'),'--local','--output',str(dst),'--job-id',dst.name,'--launch-command',str(dst/'prepared.json')];os.execv(sys.executable,argv)
if __name__=='__main__':main()
