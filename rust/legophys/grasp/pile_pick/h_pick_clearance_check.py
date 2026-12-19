"""Read immutable originals and evaluate old/alternative headings with FK only; no control, step or replay."""
import json,sys
from pathlib import Path
import numpy as np
import legophys
from legophys import robot_file
import hashlib,math
import pick_plan as plan,jaw_geom
from h_pick_clearance import Sweep

for arg in sys.argv[1:]:
    row=Path(arg);m=json.loads((row/'manifest.json').read_text()); f=row/'episode.npz'
    with f.open('rb') as fp: assert hashlib.file_digest(fp,'sha256').hexdigest()==m['recording_sha256']
    with np.load(f) as z:
        poses=z['bodies'][np.searchsorted(z['t'],.5-1e-8)];texts=json.loads(str(z['texts']));target=int(z['target']);home=z['q'][0];cmd=z['cmd'];ph=z['tick_phase'];r=json.loads(str(z['result']));obs=json.loads(str(z['touch']));oph=z['phase']
    def end(k):return cmd[np.flatnonzero(ph==k)[-1]]
    raw=Path(r['robot_file']).read_bytes();assert hashlib.sha256(raw).hexdigest()==m['robot_sha256'];doc=json.loads(raw);w=legophys.World.from_compiled(doc['mjcf_source'],json.dumps(doc['description'])); robot=robot_file.Robot(doc,m['robot_sha256']); opened=end('settle')[5]; sweep=Sweep(doc,poses,texts,target);old=sweep.check(w,home,end('approach'),end('descend'),opened,end('close')[5]);plan.JAW_TABLE=jaw_geom.jaw_table(doc,w,robot,home) if r['env'].get('JAW_PARALLEL')=='1' else None
    pts=plan.dense_points(texts[target])@plan.quat_rot(poses[target,3:]).T+poses[target,:3];h0=math.radians(r['heading_deg']); alternatives=[]
    for deg in (180,90,-90):
        g=plan.grasp_pose(w,robot,pts,h0+math.radians(deg),home)
        if g and sweep.check(w,home,g[1],g[0],opened,end('close')[5])['clear']:alternatives.append(deg)
    other=sum(any(body>0 and body!=target+1 and link in (4,5) for link,body in seen) for k,seen in zip(oph,obs) if k in ('approach','descend')); print(row.name,m['original_behavior_pass'],'old',old,'clear alternates deg',alternatives,'observed other-jaw approach/descend intervals',other,'lift mm',round(r['lift_mm'],2),flush=True)
