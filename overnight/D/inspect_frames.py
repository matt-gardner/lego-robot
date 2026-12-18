"""Read a bounded sample of completed frames from local raw export, for inspection only."""
import sys,os
from pathlib import Path
from PIL import Image,ImageDraw
p=Path(sys.argv[1]);out=Path(sys.argv[2]);w,h=256,192;size=w*h*3;n=p.stat().st_size//size;assert n>0
ids=sorted(set([0,n//3,2*n//3,n-1]));img=Image.new('RGB',(w*len(ids),h+26));
with p.open('rb') as f:
 for j,k in enumerate(ids):
  f.seek(k*size);img.paste(Image.frombytes('RGB',(w,h),f.read(size)),(j*w,26));ImageDraw.Draw(img).text((j*w+2,4),f'obs {k}',fill='white')
img.save(out)
