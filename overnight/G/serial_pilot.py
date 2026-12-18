"""One-off serial takeover at idle boundary of the running mixed collector. Never pause a physical solver. Resume previous scheduler in finally."""
from collect import *
import signal
from place_pilot import generate
pid=int(sys.argv[1]);proc=Path('/proc')/str(pid);assert (proc/'cwd').resolve()==repo and (proc/'cmdline').read_bytes().split(b'\0')[2:3]==[b'overnight/G/collect.py'];state=root/'place_pilot_schedule.json';assert not state.exists();dest=root/'place_pilot_candidates_v2.json';t0=now();children=proc/'task'/str(pid)/'children';save(state,dict(queued=t0,status='waiting_for_idle_generation_boundary',mixed_pid=pid));
def busy():return bool(children.read_text().strip()) or any(json.loads(f.read_text())['status'] in ('generating','planning_held') for f in root.glob('G*/manifest.json'))
try:
 while time.time()<cut:
  if children.read_text().strip() or not dest.is_file():time.sleep(.03);continue
  os.kill(pid,signal.SIGSTOP)
  try:
   for _ in range(100):
    if (proc/'stat').read_text().split(') ',1)[1][0]=='T':break
    time.sleep(.002)
   if (proc/'stat').read_text().split(') ',1)[1][0]!='T' or busy():continue
   if time.time()>=cut:break
   plans=json.loads(dest.read_text())['ranked'];save(state,dict(queued=t0,status='serial_pilot_active',mixed_pid=pid,mixed_child_count=0,started=now(),limit=3));generate(plans);break
  finally:os.kill(pid,signal.SIGCONT)
finally:
 save(state,dict(queued=t0,status='serial_pilot_ended',mixed_pid=pid,finished=now(),limit=3))
