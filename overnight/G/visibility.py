"""Projection of immutable destination tolerance disk onto t0 camera; test against measured non-MSAA table pixels, not private object positions."""
import numpy as np
from PIL import Image,ImageDraw

def dest_vis(cam,w,h,xy,radius,table):
 pos=np.array(cam['pos']);fw=np.array(cam['forward']);up=np.array(cam['up']);right=np.cross(fw,up);focal=h*cam['frustum_near']/(cam['frustum_top']-cam['frustum_bottom']);
 def pix(pt):
  delta=np.r_[pt,-.003]-pos;dep=float(delta@fw);assert dep>0;return [w/2+focal*(delta@right)/dep,h/2-focal*(delta@up)/dep]
 uv=pix(xy);inframe=bool(0<=uv[0]<w and 0<=uv[1]<h);pts=[tuple(pix(xy+radius*np.array([np.cos(a),np.sin(a)]))) for a in np.linspace(0,2*np.pi,73)[:-1]];mask=Image.new('1',(w,h));ImageDraw.Draw(mask).polygon(pts,fill=1);region=np.asarray(mask,dtype=bool);n=int(region.sum());nv=int((region&table).sum());center=bool(table[int(uv[1]),int(uv[0])]) if inframe else False
 return dict(projection_center_xy_px=list(map(float,uv)),center_inside_image=inframe,center_hits_visible_table=center,projected_pixels_in_frame=n,visible_destination_table_pixels=nv,region_partially_visible=bool(0<nv<n),grounded=bool(center and nv),criterion='center pixel must be measured table geom; also report visible pixels in clipped goal disk. In-frame projection alone is not visibility.')
