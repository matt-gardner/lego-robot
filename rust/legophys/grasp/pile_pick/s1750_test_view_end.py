"""Artifact regression: exactly one held VIEW suffix in actions and frames, visible named target through endpoint.
Invoke on a real recording. Negative: view39b.npz must fail before rendering (ends at home).
"""
import json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image

f=Path(sys.argv[1]); d=np.load(f); r=json.loads(str(d['result'])); assert r['command']=='view' and r['pass']
k=r['view']['hold_ticks']; assert k*r['dt'] >= .999
assert set(d['tick_phase']) <= {'approach','settle','view'} and np.all(d['tick_phase'][-k:]=='view'), 'terminal actions must look, not retract/rest'
assert np.all(d['cmd'][-k:]==d['cmd'][-1]); assert len(d['cmd'])==len(d['tick_phase']) and abs(len(d['cmd'])*r['dt']-d['t'][-1])<1e-8
ix=np.flatnonzero(d['phase']=='view'); assert len(ix)>=30 and np.array_equal(ix,np.arange(ix[0],len(d['t']))), 'terminal observed frames must look'
a={k:d[k] for k in ('texts','target','rim','result','goal','version')}; a.update({k:d[k][ix] for k in ('q','t','phase','bodies','links')})
with tempfile.TemporaryDirectory() as td0:
    td=Path(td0); np.savez(td/'hold.npz',**a); reg=f.with_suffix('.wrist_region.json')
    env=dict(os.environ,WRIST='1',NO_BOX='1',TINT=str(int(d['target'])),WRIST_REGION_JSON=str(reg),LP_NUM_THREADS='2')
    subprocess.run([sys.executable,str(Path(__file__).with_name('pp_render.py')),str(td/'hold.npz'),str(td/'frames'),'--size','640x480'],env=env,check=True)
    regions=json.loads(reg.read_text()); assert len(regions)==len(ix)
    # Predeclared for the distinctive s1750 frame: at least 1% of image area, at least 40 px extent in both axes.
    for i,rec in enumerate(regions):
        assert abs(rec['t']-a['t'][i])<1e-12 and rec['pixels']>=3072,rec
        x0,y0,x1,y1=rec['bbox_xyxy']; assert x1-x0>=40 and y1-y0>=40,rec
    with (td/'frames'/'frames.rgb').open('rb') as rgb:
        rgb.seek(-640*480*3,2); Image.frombytes('RGB',(640,480),rgb.read()).save(f.with_suffix('.final_wrist.png'))
    print('Terminal VIEW:',k,'held commands;',len(ix),'actual wrist frames, min visible pixels:',min(x['pixels'] for x in regions),'final',regions[-1])
