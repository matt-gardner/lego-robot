"""One optional overflow worker per expensive stage. The primary owns the queue head; we claim the tail only when >=4 jobs wait, favoring originals (including negatives) that would otherwise starve. No new starts past cutoff."""
from post import *
kind=sys.argv[1];assert kind in ('images','check')
while time.time()<cut:
 queue=[]
 for f in root.glob('D*/manifest.json'):
  m=json.loads(f.read_text());d=f.parent
  if m['status']!='recorded' or (d/f'{kind}.json').exists():continue
  # Don't join primary or an interrupted stage. Preserve receipts for diagnosis.
  if (d/('images.log' if kind=='images' else 'motion.log')).exists():continue
  r=m['result'];success=r.get('pass') or r.get('grasp_pass') or (r.get('picked') and r.get('placed'));queue.append((not success,m['attempt_id'],d))
 if len(queue)<4:
  time.sleep(20);continue
 d=max(queue)[-1];print(kind,'overflow',d.name,flush=True)
 subprocess.run([sys.executable,str(Path(__file__).with_name('one.py')),kind,str(d)],cwd=repo)
