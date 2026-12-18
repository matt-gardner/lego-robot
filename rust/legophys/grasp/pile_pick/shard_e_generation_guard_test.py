"""Lock-only subprocess regression; no physics or shared output touched."""
import fcntl,os,subprocess,sys,tempfile
from pathlib import Path
from shard_e_generation_guard import acquire
if len(sys.argv)>1:
 row=Path(sys.argv[1]);fd=acquire(row);assert fd is not None;os.execv(sys.executable,[sys.executable,'-c','import sys; print("exec-held",flush=True);sys.stdin.readline()'])
else:
 with tempfile.TemporaryDirectory() as td:
  out=Path(td)/'overnight-20261218'/'E';out.mkdir(parents=True);row=out/'example';proc=subprocess.Popen([sys.executable,__file__,str(row)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
  try:
   assert proc.stdout.readline().strip()=='exec-held'
   with (out/'.generation.lock').open('rb') as test:
    try:fcntl.flock(test,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:pass
    else:raise AssertionError('lease lost across exec')
   proc.stdin.close();assert proc.wait(timeout=5)==0
   with (out/'.generation.lock').open('rb') as test:fcntl.flock(test,fcntl.LOCK_EX|fcntl.LOCK_NB)
  finally:
   if proc.poll() is None:proc.kill();proc.wait()
 print('exclusive lease survives exec, releases on exit')
