"""One passive replay of the retained PLACE. Store detailed ledger only on the five flagged bins.
The hashed local trusted pickle is diagnostic data, never read from third parties.
"""
import gzip,hashlib,json,os,pickle,sys
from pathlib import Path
import numpy as np

src,out=map(Path,sys.argv[1:]); out.mkdir(exist_ok=False); d=np.load(src); result=json.loads(str(d['result'])); verify=json.loads(src.with_suffix('.verify.json').read_text()); sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(src)==verify['sha256'];
for k,v in result['env'].items():
    if v is None: os.environ.pop(k,None)
    else: os.environ[k]=v
os.environ.update(PILE=result['pile'],ROBOT_FILE=result['robot_file'])
import legophys,pile_pick as p
assert sha(legophys._native.__file__)==verify['native_sha256'] and sha(p.ROBOT)==verify['robot_sha256'] and verify['config']==legophys.CONFIG
w,_,pile,_,_=p.build(); assert w.dt==.002; q=d['q']; b=d['bodies']; l=d['links']; cmds=d['cmd']; phases=d['tick_phase']; ticks=np.rint(d['t']/w.dt).astype(int); fi=0
meta=dict(source=str(src),source_sha256=sha(src),native_sha256=verify['native_sha256'],robot_sha256=verify['robot_sha256'],config=legophys.CONFIG,dt=w.dt,parts=[r['part_id'] for r in pile['plan']],mass_properties=w.body_mass_properties(),windows=verify['flagged_100ms_gt_1uJ'],capture='substeps=True; original tick-average gate reconstructed from the same impulses; archive before analysis',jaw_link_names=json.loads(p.ROBOT.read_text())['description']['link_names']); (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
raw=out/'windows.pickle.gz'; ph=phases
with gzip.open(raw,'wb',compresslevel=1) as fh:
    for i in range(len(cmds)+1):
        if fi<len(ticks) and ticks[fi]==i:
            assert all(np.array_equal(x,y) for x,y in [(q[fi],w.joints()),(b[fi],w.poses()),(l[fi],w.arm_poses())]), f'divergence at frame {fi} tick {i}'
            fi+=1
        if i==3050:
            fh.flush(); (out/'through_windows.json').write_text(json.dumps(dict(tick=i,time=w.time,exact_frames=fi)))
        if i==len(cmds): break
        if i==2800:w.configure_impulse_ledger(True,substeps=True)
        if i==3050:w.configure_impulse_ledger(False)
        capture=2800<=i<3050
        if capture: pre=(w.poses(),w.velocities(),w.joints(),w.joint_velocities());
        p.control(w,cmds[i]); w.step(1)
        if capture:
            post=(w.poses(),w.velocities(),w.joints(),w.joint_velocities()); led=w.impulse_ledger()['last_native_interval']; pickle.dump((i,str(ph[i]),pre,post,led),fh,protocol=5)
        if (i+1)%500==0:print('tick',i+1,'exact frames',fi,flush=True)
assert fi==len(ticks); (out/'replay.json').write_text(json.dumps(dict(bit_exact_all_frames=True,frames=fi,ticks=len(cmds),capture_ticks=[2801,3050],window_archive_sha256=sha(raw),terminal_s=w.time),indent=2)+'\n');print('exact replay complete',fi,flush=True)
