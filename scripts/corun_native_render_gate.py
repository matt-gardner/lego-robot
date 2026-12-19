"""Run independent Metal qualification once while recording live trainer/resource overlap. Never start or stop a trainer."""
import argparse,ctypes,json,os,signal,subprocess,sys,time
from pathlib import Path
import psutil
from so101.control_model.dense_tape import read,write
from so101.control_model.dense_render_memory import _Usage


def main():
    p=argparse.ArgumentParser();p.add_argument('parent',type=Path);p.add_argument('out',type=Path);a=p.parse_args();out=a.out;out.mkdir(exist_ok=False);v=a.parent;state=read(v/'sync_status.json');pid=state['pid'];assert state['state']=='running' and 'so101.train_entity_sim' in psutil.Process(pid).cmdline();env={**os.environ,**read(v/'prepared.json')['env']};lib=ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage;lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p];lib.restype=ctypes.c_int
    start=time.time();src=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();baseline=read(v/'training/sft_training.json')['steps'];write(out/'start.json',dict(at=start,trainer_pid=pid,baseline_step=baseline[-1]['step'],baseline_last_steps=[(r['step'],r['step_seconds']) for r in baseline[-8:]],git_sha=src));deadline=time.monotonic()+2400
    with (out/'native-qualification.log').open('x') as log,(out/'corun.jsonl').open('x') as telemetry,subprocess.Popen([sys.executable,'-u','scripts/qualify_dense_render_pool.py'],env=env,stdout=log,stderr=subprocess.STDOUT) as proc:
        try:
            while proc.poll() is None:
                group=[proc.pid]+[x.pid for x in psutil.Process(proc.pid).children(recursive=True)];foot={}
                for i in [pid,*group]:
                    u=_Usage();
                    if lib(i,0,ctypes.byref(u))==0:foot[i]=int(u.footprint)
                pressure=int(subprocess.check_output(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level']));avail=psutil.virtual_memory().available;row=dict(t=time.time(),trainer_pid=pid,renderer_pids=group,footprints=foot,sum_trainer_plus_render_bytes=sum(foot.values()),available_bytes=avail,pressure=pressure,draw_things_pids=[x.pid for x in psutil.process_iter(['name']) if 'draw things' in (x.info['name'] or '').lower() or 'draw-things' in (x.info['name'] or '').lower() or 'draw-things-cli' in (x.info['name'] or '').lower()]);telemetry.write(json.dumps(row)+'\n');telemetry.flush()
                if pressure>=4 or avail<12*2**30 or sum(foot.values())>52*2**30:raise MemoryError(f'co-run memory guard: {row}')
                if time.monotonic()>deadline:raise TimeoutError('bounded native comparison')
                time.sleep(2)
            if proc.returncode:raise RuntimeError(f'native gate exit {proc.returncode}; see native-qualification.log')
            end=time.time();assert '"status": "passed"' in (out/'native-qualification.log').read_text();write(out/'result.json',dict(status='passed',start=start,end=end,trainer_steps=[(r['step'],r['step_seconds']) for r in read(v/'training/sft_training.json')['steps'] if start<=r['completed_at']-r['step_seconds'] and r['completed_at']<=end],git_sha=src))
        except BaseException as e:
            if proc.poll() is None:
                for child in psutil.Process(proc.pid).children(recursive=True):
                    try:child.terminate()
                    except psutil.NoSuchProcess:pass
                proc.terminate()
            write(out/'result.json',dict(status='stopped',error=str(e),at=time.time(),git_sha=src));raise
if __name__=='__main__':main()
