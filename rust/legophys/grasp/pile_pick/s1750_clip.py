"""Encode replay kinematics at 10 fps (every third recorded frame), with phase strip and wrist panel for VIEW."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import imageio_ffmpeg
from PIL import Image, ImageDraw

src = Path(sys.argv[1]); dest = src.with_suffix('.mp4')
with np.load(src,allow_pickle=False) as d:
    r=json.loads(str(d['result'])); cmd=r.get('command') or ('grasp' if r.get('env',{}).get('GRASP_ONLY')=='1' else 'place')
    arr={k:d[k] for k in ('texts','target','rim','result','goal','version')}
    ix=np.unique(np.r_[np.arange(0,len(d['t']),3),len(d['t'])-1])
    arr.update({k:d[k][ix] for k in ('q','t','phase','bodies','links')})
    target=int(d['target']); fps=10
sz=(480,352); w,h=sz; wrist=cmd=='view'; panes=1+int(wrist); outsize=(w*panes,h+48)
with tempfile.TemporaryDirectory() as tmp:
    td=Path(tmp); np.savez(td/'poses.npz',**arr)
    files=[]
    for i in range(panes):
        raw=td/f'r{i}'; v=os.environ.get('CLIP_CAM','0.22,0.0,0.04,0.29,235,-27')
        env=dict(os.environ, FOLLOW=os.environ.get('CLIP_FOLLOW','1'), WRIST=str(i),LP_NUM_THREADS='2', MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless')
        if cmd in ('view','grasp'): env.update(NO_BOX='1',TINT=str(target))
        subprocess.run([sys.executable,str(Path(__file__).with_name('pp_render.py')),str(td/'poses.npz'),str(raw),'--size',f'{w}x{h}','--cam',v],env=env,check=True)
        files.append(open(raw/'frames.rgb','rb'))
    enc=imageio_ffmpeg.write_frames(str(dest),outsize,fps=fps,codec='libx264',quality=8,output_params=['-threads','2','-movflags','+faststart']);enc.send(None)
    ph=arr['phase']; sample=sorted(set([0,len(ph)-1]+[int(j[len(j)//2]) for k in dict.fromkeys(ph) if len(j:=np.flatnonzero(ph==k))]))
    sheet=Image.new('RGB',(480*2,200*((len(sample)+1)//2)), '#181818'); ns=0
    for k,t in enumerate(arr['t']):
        im=Image.new('RGB',outsize,'#151515'); dr=ImageDraw.Draw(im)
        for i,fh in enumerate(files): im.paste(Image.frombytes('RGB',sz,fh.read(w*h*3)),(i*w,24))
        dr.text((8,5),f's01750   {cmd.upper()}   {r["part"]}  [body {target}]    {ph[k]}   {t:.2f} s',fill='white')
        dr.text((8,h+29),('Orange: target' if cmd in ('grasp','view') else 'Red: target | Green: destination')+'    SO-101 / exact Rust dynamics',fill='white')
        if wrist: dr.text((w+8,5),'Wrist camera',fill='white')
        enc.send(im.tobytes())
        if k in sample:
            thumb=im.copy(); thumb.thumbnail((480,200)); sheet.paste(thumb,((ns%2)*480,(ns//2)*200)); ns+=1
            if wrist and ph[k]=='view': im.save(src.with_suffix('.hold.png'))
    enc.close(); sheet.save(src.with_suffix('.strip.jpg'),quality=92)
