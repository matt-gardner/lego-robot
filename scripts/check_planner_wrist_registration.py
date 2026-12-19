"""Render current live actor film once to review a source-wrist annotation. No segmentation or pose labels passed to annotator."""
import argparse
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from so101.experimental_wrist_replay import ReplayWristScene
from so101.control_model.dense_tape import read,write,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode',type=Path);p.add_argument('annotation',type=Path);p.add_argument('out',type=Path);a=p.parse_args();md=read(a.episode/'episode.json');anno=read(a.annotation);assert md['recording_id']==anno['recording_id'];a.out.mkdir(parents=True,exist_ok=False)
    rgb=ReplayWristScene.open(Path(md['dense_recording']),variant='metal_ad_rgb').render_wrist(anno['source_frame']);h,w,_=rgb.shape;im=Image.fromarray(rgb);im.save(a.out/'current-wrist.png');draw=ImageDraw.Draw(im);corners=np.array(anno['annotated_corners_xy'])*np.array([w,h])/np.array(anno['camera_size']);draw.line([tuple(x) for x in [*corners,corners[0]]],fill=(0,255,0),width=1);im.resize((w*2,h*2)).save(a.out/'overlay.png');write(a.out/'receipt.json',dict(acting_rgb_sha256=sha(a.out/'current-wrist.png'),annotation_sha256=sha(a.annotation),recording_id=md['recording_id'],frame=anno['source_frame'],status='visual-registration-check-only',hidden_pose_or_mask_to_annotator=False))
if __name__=='__main__':main()
