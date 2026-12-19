"""One-shot generator handoff: wait for the named private PLACE's terminal manifest.
Never stop the attempt's subprocess or touch another lane. Abort on identity/race.
"""
import fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path


def main(root,row,owner):
    root=root.resolve(); repo=Path(__file__).resolve().parents[2]; proc=Path('/proc')/str(owner)
    lock=root/'generation.lock'; assert root.name=='continuous-001' and row.parent.resolve()==root
    assert proc.joinpath('cwd').resolve()==repo and b'day/I/collect.py' in proc.joinpath('cmdline').read_bytes().split(b'\0')
    pidfd=os.pidfd_open(owner); sig=lambda s:signal.pidfd_send_signal(pidfd,s)
    def owns():
        rows=subprocess.check_output(['lslocks','-nr','-o','PID,PATH'],text=True).splitlines()
        return [r.split()[0] for r in rows if r.split()[-1]==str(lock)]==[str(owner)]
    def rows():return set(root.glob('I*/manifest.json'))
    orig=rows(); manifest=row/'manifest.json'; active={'generating','planning_held'}
    def read():return json.loads(manifest.read_text())
    assert owns() and read()['command']=='place' and read()['status'] in active
    while read()['status'] in active:time.sleep(.1)
    assert owns() and rows()==orig
    sig(signal.SIGSTOP); terminated=False
    try:
        assert rows()==orig and owns() and read()['status'] not in active
        # Terminal manifest can be published by held_place just before exit.
        # Allow that child to finish naturally; do not kill its group or a new worker.
        for pid in (proc/'task'/str(owner)/'children').read_text().split():
            child=Path('/proc')/pid
            while child.exists() and child.joinpath('stat').read_text().split(') ')[1][0]!='Z':
                args=child.joinpath('cmdline').read_bytes().split(b'\0'); assert any(a.endswith(b'/held_place.py') for a in args) and os.fsencode(row) in args
                time.sleep(.1)
        assert rows()==orig and owns(); sig(signal.SIGTERM); terminated=True
    finally:sig(signal.SIGCONT)
    assert terminated
    # Verify actual lock release. collect itself acquires the only generation lock.
    for _ in range(100):
        if not owns():break
        time.sleep(.05)
    with lock.open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('handoff after',row.name,read()['status'],'old owner',owner,flush=True)
    os.chdir(repo);os.environ['DAY_I_CONTINUOUS']='1';os.execv(sys.executable,[sys.executable,'-u','day/I/collect.py'])

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
