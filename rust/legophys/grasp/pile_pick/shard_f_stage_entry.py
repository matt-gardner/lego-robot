"""Safe scheduler replacement boundary. Runs before any imagery, replay tick, or input file write."""
import json,os,time
from pathlib import Path

def enter(row,stage):
 row=Path(row);root=row.parent
 if root.name!='F' or root.parent.name!='overnight-20261218' or os.environ.get('F_SCHEDULER_VERSION')=='2' or not (root/'post_v2.request').exists():return
 pp=os.getppid();cmd=Path(f'/proc/{pp}/cmdline').read_bytes().split(b'\0');owner='preverify' if any(x.endswith(b'shard_f_preverify.py') for x in cmd) else 'review' if any(x.endswith(b'shard_f_review.py') for x in cmd) else 'other'
 with (root/f'post_v2_{owner}.parked.json').open('x') as out:json.dump(dict(owner=owner,parent_pid=pp,stage=stage,row_id=row.name,observed_at=time.time(),physics_ticks=0,images_rendered=0),out)
 while True:time.sleep(10)
