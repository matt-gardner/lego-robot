"""Raster-only 10fps review: uniformly sample native frames, carry source timestamps and phases."""
from pathlib import Path
import sys, os, json, subprocess, tempfile
import numpy as np
import imageio.v2 as iio
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick'; path=Path(sys.argv[1]); base=path.with_suffix(''); d=np.load(path); target=int(d['target']); r=json.loads(str(d['result'])); ticks=d['t']; sel=np.arange(0,len(ticks),3); sel=np.unique(np.r_[sel,len(ticks)-1]);
tan=(target==59 and r['part']=='925p0h'); yellow=(target==23 and r['part']=='803'); az=235+float(r['env']['PILE_YAW_DEG'])-158.02130077675983 if yellow else 235; az=float(os.environ.get('MOVIE_AZ',az)); cam=f'0.24,0,0.04,{0.285 if yellow else 0.22},{az},-32'; base=base.with_name(base.name+os.environ.get('MOVIE_SUFFIX','')); color='tan 1x8' if tan else ('yellow' if yellow else 'red')
with tempfile.TemporaryDirectory() as tmp:
 tmp=Path(tmp); fields=('t','q','phase','bodies','links'); np.savez(tmp/'sample.npz',**{k:d[k][sel] for k in fields},**{k:d[k] for k in ('texts','target','goal','rim','result','version')});
 subprocess.run([sys.executable,str(P/'pp_render.py'),str(tmp/'sample.npz'),str(tmp),'--size','512x384','--cam',cam],env={**os.environ,**({'NO_BOX':'1'} if yellow or tan else {}),'MUJOCO_GL':'egl','PYOPENGL_PLATFORM':'egl','EGL_PLATFORM':'surfaceless','FOLLOW':'1','LP_NUM_THREADS':'3'},check=True)
 meta=json.loads((tmp/'meta.json').read_text()); raw=np.memmap(tmp/'frames.rgb',dtype=np.uint8,mode='r',shape=(len(sel),384,512,3)); phases=d['phase'][sel]; strip=[]; picked=set(); tmpmp4=base.with_suffix('.partial.mp4');
 with iio.get_writer(str(tmpmp4),fps=10,codec='libx264',quality=8) as wr:
  for i,s in enumerate(sel):
   im=Image.fromarray(raw[i]); draw=ImageDraw.Draw(im); draw.rectangle((0,0,512,32),fill='black'); draw.text((5,2),f"Pile {Path(r['pile']).parent.name[-4:]} | {r['part']} ({color}) | {path.stem} | {phases[i]} | {ticks[s]:.2f}s",fill='white'); draw.text((5,16),'SO-101 / legophys 0.6.18 exact / recorded poses at 10 fps',fill='white'); wr.append_data(np.asarray(im));
   if i==len(sel)-1 or (i<len(sel)-1 and phases[i+1]!=phases[i]): strip.append(im.resize((256,192)))
 tmpmp4.replace(base.with_suffix('.mp4')); sheet=Image.new('RGB',(3*256,((len(strip)+2)//3)*192));
 for i,im in enumerate(strip):sheet.paste(im,((i%3)*256,(i//3)*192))
 sheet.save(base.with_suffix('.phases.jpg')); base.with_suffix('.render.json').write_text(json.dumps({'frames':len(sel),'sampled_indices':sel.tolist(),'raster_link_deviation_mm':meta['max_link_mismatch_mm'],'fps':10},indent=1)+'\n')
