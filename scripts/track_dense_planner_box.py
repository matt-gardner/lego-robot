"""Conservative causal tracking from a reviewed *whole-object* wrist box. No mask fits, prediction through loss, or future frames."""
import argparse, hashlib
from pathlib import Path
import cv2
import numpy as np
from so101.control_model.dense_tape import read,write,sha,starts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('packet','episode','annotation','review','out'):p.add_argument(key,type=Path)
    a=p.parse_args();d=a.packet;md=read(a.episode/'episode.json');anchor=read(a.annotation);review=read(a.review);assert review['annotation_sha256']==sha(a.annotation) and review['geometry_known'] and review['visible'];assert md['recording_id']==d.name==anchor['recording_id']==review['recording'];assert sha(a.episode/'frames.jsonl')==md['frames_sha256']
    import json
    rows=[json.loads(line) for line in (a.episode/'frames.jsonl').read_text().splitlines()];eligible={rows[i]['source_frame']:rows[i]['tick'] for i in starts(rows,4,50)};f0=anchor['source_frame'];assert eligible[f0]==anchor['tick'];corn=np.asarray(anchor['annotated_corners_xy']);x0,y0=np.floor(corn.min(0)).astype(int);x1,y1=np.ceil(corn.max(0)).astype(int)+1
    a.out.mkdir(parents=True,exist_ok=False)
    with np.load(d/'inputs.npz',allow_pickle=False) as archive:frames=archive['rgb_wrist'];times=archive['obs_time_s']
    first=frames[f0];assert hashlib.sha256(first.tobytes()).hexdigest()==anchor['wrist_rgb_sha256'];h,w=first.shape[:2];box=np.array(anchor['full_box_cxcywhr']);template=first[y0:y1,x0:x1].copy();last=(x0,y0);scale=1.;out=[];bad=None
    for f in range(f0,max(eligible)+1):
        rgb=frames[f];assert int(round(times[f]/.002))==eligible[f]
        if f==f0: x,y=last;score=1.;margin=1.;photo=0.
        else:
            # Search only a bounded physical displacement, but reject ambiguous local matches.
            ox=max(0,last[0]-12);oy=max(0,last[1]-12); roi=rgb[oy:min(h,last[1]+int(template.shape[0]*scale)+16),ox:min(w,last[0]+int(template.shape[1]*scale)+16)];opts=[]
            for z in np.arange(.85,1.251,.025):
                if abs(z-scale)>.08:continue
                t=cv2.resize(template,None,fx=z,fy=z);hh,ww=t.shape[:2]
                if hh>len(roi) or ww>roi.shape[1]:continue
                m=cv2.matchTemplate(roi,t,cv2.TM_CCOEFF_NORMED);_,v,_,(xx,yy)=cv2.minMaxLoc(m);opts.append((v,z,xx,yy,hh,ww,m,t))
            if not opts:bad={'frame':f,'reason':'no bounded search support'};break
            score,z,xx,yy,hh,ww,m,t=max(opts,key=lambda o:o[0]);ygrid,xgrid=np.indices(m.shape);alt=m[(abs(xgrid-xx)>max(3,ww//3))|(abs(ygrid-yy)>max(3,hh//3))];margin=score-(float(alt.max()) if alt.size else -1.)
            photo=float(np.abs(roi[yy:yy+hh,xx:xx+ww].astype(float)-t).mean()/255);x=ox+xx;y=oy+yy
            if score<.92 or margin<.12 or photo>.055 or max(abs(x-last[0]),abs(y-last[1]))>10 or x<=0 or y<=0 or x+ww>=w or y+hh>=h:
                bad=dict(frame=f,reason='full-template identity/appearance or motion support lost; geometry and visibility unknown',score=score,margin=margin,photo=photo);break
            scale=float(z);last=(x,y)
        b=box.copy();b[0]=(x+(box[0]*w-x0)*scale)/w;b[1]=(y+(box[1]*h-y0)*scale)/h;b[2:4]*=scale
        out.append(dict(frame=f,tick=eligible[f],role=anchor['role'],box_known=True,visible=True,full_box_cxcywhr=b.tolist(),confidence=score,uniqueness_margin=margin,photometric_error=photo,rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))
    write(a.out/'track.json',dict(schema='causal-full-template-wrist-track-v1',status='candidate track; independent keyframe check required',recording=d.name,anchor_sha256=sha(a.annotation),review_sha256=sha(a.review),direction='forward only; compare to original full template, never fit a visible remnant',rows=out,first_unresolved=bad));print(d.name,len(out),'candidate starts',out[0]['frame'],out[-1]['frame'],bad)
if __name__=='__main__':main()
