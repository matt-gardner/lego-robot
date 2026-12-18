"""One exclusive E dynamics generation lease; preserve it across radial->dense execve. Replay has a separate bounded worker."""
import fcntl,os,time
from pathlib import Path

def acquire(row):
 out=row.parent
 if out.name!='E' or out.parent.name!='overnight-20261218':return
 fd=os.open(out/'.generation.lock',os.O_CREAT|os.O_RDWR,0o644);fcntl.flock(fd,fcntl.LOCK_EX);os.set_inheritable(fd,True)
 # Bridge the two pre-lease jobs already in flight at deployment. Match exact E attempt paths
 # in current processes, never wait on stale manifests or repeat an incomplete run.
 earlier=(out/'E-heldleaf-1736-place',out/'E-000-1711-grasp'/'episode.npz')
 while True:
  found=False
  for entry in Path('/proc').glob('[0-9]*/cmdline'):
   try:args=entry.read_bytes().split(b'\x00')
   except (FileNotFoundError,PermissionError,ProcessLookupError):continue
   if entry.parent.name==str(os.getpid()):continue
   if any(x.endswith((b'shard_c_grasp_first.py',b'dense_run.py')) for x in args) and any(os.fsencode(x) in args for x in earlier):found=True;break
  if not found:break
  time.sleep(2)
 return fd
