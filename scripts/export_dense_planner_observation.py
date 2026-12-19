"""Export only the public command source and current wrist RGB for causal planner annotation, never simulation poses/labels."""
import argparse,hashlib,io,json,zipfile
from pathlib import Path
from PIL import Image,ImageDraw
from so101.control_model.dense_tape import read,write,sha


def load_frame(path,index):
    with zipfile.ZipFile(path) as z:
        name=f'{index:06d}.png';data=z.read(name)
    im=Image.open(io.BytesIO(data)).convert('RGB');return im,dict(archive=path.name,member=name,sha256=hashlib.sha256(data).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet',type=Path);p.add_argument('frame',type=int);p.add_argument('out',type=Path);a=p.parse_args();d=a.packet;cmd=read(d/'public_command.json');assert a.frame>=0
    if cmd.get('source_camera')=='fixed_external':
        import numpy as np
        assert cmd['source_tick']==0 and sha(d/'public_source.png')==cmd['source_rgb_sha256']
        src=Image.open(d/'public_source.png').convert('RGB');sref=dict(file='public_source.png',sha256=cmd['source_rgb_sha256']);rec=read(d/'inputs.receipt.json');assert rec['camera']=='wrist_cam'
        with np.load(d/'inputs.npz',allow_pickle=False) as z:rgb=z['rgb_wrist'][a.frame]
        wr=Image.fromarray(rgb);wref=dict(file='inputs.npz',array='rgb_wrist',frame=a.frame,sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
    else:
        assert cmd['source_camera']=='external' and cmd['source_timestamp']==0
        src,sref=load_frame(d/'external.png.zip',0);wr,wref=load_frame(d/'wrist.png.zip',a.frame)
    a.out.mkdir(parents=True,exist_ok=False)
    disp=src.copy();draw=ImageDraw.Draw(disp)
    # Normalized dimensions in command boxes are expressed on the source frame.
    if 'target_click_xy' in cmd:
        x,y=cmd['target_click_xy'];draw.ellipse((x-3,y-3,x+3,y+3),outline='magenta',width=2)
    for e in cmd.get('entities',[]):
        cx,cy,major,minor,theta=e['box_cxcywhr'];sx,sy=src.size
        # Mark source click/center only; no candidate wrist answer drawn or inferred.
        x,y=cx*sx,cy*sy;draw.ellipse((x-3,y-3,x+3,y+3),outline='magenta',width=2)
    sheet=Image.new('RGB',(disp.width+wr.width,max(disp.height,wr.height)));sheet.paste(disp,(0,0));sheet.paste(wr,(disp.width,0));sheet.resize((sheet.width*2,sheet.height*2)).save(a.out/'observation.png')
    write(a.out/'observation.json',dict(schema='causal-cross-view-annotation-input-v1',command=cmd,command_sha256=sha(d/'public_command.json'),source=sref,wrist=wref,source_frame=0,current_frame=a.frame,panel='left command-time source selection (magenta center), right unmarked current wrist',accessed_future_frames=False,accessed_sim_poses=False,annotation_status='awaiting grounding, no box inferred',output_contract='full wrist oriented geometry per selected role if supported, explicit unknown otherwise; visibility separate'))
if __name__=='__main__':main()
