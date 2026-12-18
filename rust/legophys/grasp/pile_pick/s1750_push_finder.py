"""Geometry-only diagnostics for another s1750 push: visible collision surfaces projected vertically.
Rank geometry under a closed-jaw path, and retain only predeclared goals (no endpoint fitting).
"""
import colorsys,json,math,os,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
import pile_pick as p, pick_plan as plan
from push_try import load

out=Path(sys.argv[1]);out.mkdir(exist_ok=True); pj,P,texts=load(os.environ['PILE']); parts=[r['part_id'] for r in pj['plan']]; wp=p.world_points(P,[plan.dense_points(t,spacing=.0018) for t in texts]);
# Orthographic top diagnostic: highest occupied surface in 2 mm bins.
D=np.vstack(wp); ids=np.repeat(np.arange(len(wp)),[len(x) for x in wp]); scale=2500; xy=np.rint((D[:,:2]+[.165,.145])*scale).astype(int); xy[:,1]=720-xy[:,1]; im=Image.new('RGB',(960,760),'#181818');dr=ImageDraw.Draw(im); pal=[tuple(round(255*x) for x in colorsys.hsv_to_rgb((k*.618)%1,.6,.87)) for k in range(len(P))]
for j in np.argsort(D[:,2]):
    x,y=xy[j];dr.rectangle((x-2,y-2,x+2,y+2),fill=pal[ids[j]])
for j in [33,43,78,39,50,53,52,36,49,47,19,87,27,84,67,81,77,34,25,40,65]:
    v=wp[j];c=(v.min(0)+v.max(0))/2; x,y=((c[:2]+[.165,.145])*scale);dr.text((x,720-y),str(j),stroke_width=2,stroke_fill='black',fill='white')
im.save(out/'top-surface.png');
# Look at isolated distal edges of each target. In pile coords evaluate approach and stroke
# of a 9 mm radius closed pusher at low contact height, plus the target's translated footprint.
# Geometry only: no acceptance by these proxies; actual arm simulation still required.
rows=[];cen=np.mean(D[:,:2],0)
for t in range(len(P)):
    if t in [43,50]:continue
    v=wp[t];lo=v.min(0);hi=v.max(0);ct=(lo+hi)/2;span=hi-lo
    if np.linalg.norm(ct[:2]-cen)<.055 or max(span[:2])>.125 or span[2]>.055:continue
    oth=D[ids!=t]; orig=np.asarray(p.shape_points(texts[t])); R=p.quat_rot(P[t,3:]);deg=math.degrees(math.acos(min(1.,abs(R[2]).max())));low=lo[2]; height=span[2];
    # obstacle above lowest 1.5 mm of target and outside ground; filter out lower supports
    above=oth[oth[:,2]>low+.0015]; tree=cKDTree(above[:,:2]);spt=v[::max(1,len(v)//180),:2];
    # Localize rear face at each lateral offset. Exclude target itself or supports below prismatic stroke.
    for ang in np.arange(0,360,15):
        u=np.array([math.cos(math.radians(ang)),math.sin(math.radians(ang))]);k=np.array([-u[1],u[0]]);a=(v[:,:2]-ct[:2])@u;b=(v[:,:2]-ct[:2])@k
        for off in np.unique(np.round([0., .6*float(b.min()), .6*float(b.max())],6)):
            sel=abs(b-off)<.0045
            if not np.any(sel):continue
            rear=float(a[sel].min());patch=sel & (a<=rear+.004);z=float(np.min(v[patch,2]));top=float(np.max(v[patch,2])); dz=top-z
            if dz<.002:continue
            contact=ct[:2]+off*k+rear*u; st=contact-.018*u; en=contact+.021*u
            line=np.linspace(st,en,16); sweep=np.concatenate([spt+ds*u for ds in [0,.007,.015,.022]]);ds=float(tree.query(sweep)[0].min()); pad=float(tree.query(line)[0].min());pre=float(tree.query(line[:7])[0].min());
            # Empirical feasibility signal: avoid clutter where the pinched jaw would descend/strike.
            score=min(pad,.020)+.40*min(pre,.030)+.36*min(ds,.015)-.10*abs(off)-.10*abs(low-p.TABLE_Z)
            rows.append(dict(t=t,part=parts[t],ang_deg=int(ang),local_off_m=float(off),score=float(score),pad_clear_mm=pad*1e3,approach_clear_mm=pre*1e3,part_clear_mm=ds*1e3,contact_xy=contact.tolist(),face_low_m=z,face_high_m=top,center_xy=ct[:2].tolist(),tilt_deg=deg))
rows.sort(key=lambda r:-r['score']); (out/'rank.json').write_text(json.dumps(rows,indent=1));seen=set()
for r in rows:
    if r['t'] in seen:continue
    seen.add(r['t']);print(r['t'],r['part'],'angle',r['ang_deg'],'off',round(r['local_off_m']*1e3,1),'pad/target/approach',*[round(r[k],1) for k in ['pad_clear_mm','part_clear_mm','approach_clear_mm']]);
    if len(seen)>=12:break
