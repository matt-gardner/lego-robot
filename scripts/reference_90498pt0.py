"""Read the original 90498pt0 asset and report the two mutually exclusive top-face definitions.

Optional preview is a scaled copy of the ORIGINAL PNG, not a provider render.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('library',type=Path);p.add_argument('--preview',type=Path);a=p.parse_args()
    root='ldraw/parts/';part='90498pt0.dat'
    with zipfile.ZipFile(a.library) as z:
        data=z.read(root+part);lines=data.decode('utf-8-sig').splitlines()
        idx=next(i for i,s in enumerate(lines) if s.startswith('0 !TEXMAP START PLANAR '));fields=lines[idx].split();anchors=list(map(float,fields[4:13]));tex=root+'textures/'+fields[13]
        marked=lines[idx+1].removeprefix('0 !: ');fallback=lines[idx+3];assert lines[idx+2]=='0 !TEXMAP FALLBACK' and marked==fallback
        assert 'without Top Face' in z.read(root+'s/90498s01.dat').decode().splitlines()[0]
        q=list(map(float,marked.split()[2:]));verts=[q[n:n+3] for n in range(0,len(q),3)];assert len(verts)==4
        raw=z.read(tex);im=Image.open(io.BytesIO(raw));im.load()
        print(json.dumps(dict(part_sha256=hashlib.sha256(data).hexdigest(),texture=tex,texture_sha256=hashlib.sha256(raw).hexdigest(),dimensions=im.size,mode=im.mode,transparency=bool('transparency' in im.info or 'A' in im.getbands()),anchors=[anchors[n:n+3] for n in (0,3,6)],vertices=verts,uv_P1_origin=[[(x+160)/320,(80-z)/160] for x,y,z in verts],mapped_quad_equals_fallback=True,explicit_end=any(s=='0 !TEXMAP END' for s in lines[idx+1:]))))
        if a.preview:
            thumb=im.convert('RGBA');bg=Image.new('RGBA',im.size,(45,45,45,255));bg.alpha_composite(thumb);bg.thumbnail((720,480));bg.convert('RGB').save(a.preview)


if __name__=='__main__':main()
