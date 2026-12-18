"""One-off migration of our own two paused, seven-minute-budget dispatchers; do not interrupt live physical rollouts. Only operates on an exact shard D child/parent identity."""
from collect import *
import signal
parent,child=int(sys.argv[1]),int(sys.argv[2]);d=root/sys.argv[3];assert d.parent==root;m=json.loads((d/'manifest.json').read_text());assert m['status']=='generating';proc=Path('/proc')/str(child);pp=proc.parent/str(parent)
assert str(d/'episode.npz') in (proc/'cmdline').read_bytes().decode() and 'overnight/D/collect.py' in (pp/'cmdline').read_bytes().decode() and int((proc/'stat').read_text().split()[3])==parent and (pp/'stat').read_text().split()[2]=='T'
timeout=False
while (proc/'stat').read_text().split()[2]!='Z':
 elapsed=float(subprocess.check_output(['ps','-p',str(child),'-o','etimes='],text=True))
 if elapsed>1100:os.kill(child,signal.SIGKILL);timeout=True
 time.sleep(2)
rc=os.waitstatus_to_exitcode(int((proc/'stat').read_text().split()[51]));src=d/'episode.npz';m.update(returncode=rc,status='recorded' if rc==0 and src.exists() else 'probe_timeout' if timeout else 'no_recording',generation_ended=now(),dispatcher_budget_note='drained high-contact rollout; same engine, plan and cold reset; wall budget 1100 s')
if m['status']=='recorded':
 with np.load(src,allow_pickle=False) as rec:m['result']=json.loads(str(rec['result']));m['recording_sha256']=sha(src)
save(d/'manifest.json',m);print('drained',m['attempt_id'],m['status'],rc,flush=True);os.kill(parent,signal.SIGKILL);generate()
